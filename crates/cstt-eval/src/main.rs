// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! Measurement tool for cstt: see `docs/MEASUREMENTS.md` for what it produced.

mod cmdeval;
mod noise;
mod sets;
mod wav;

use cstt::{SpeechModel, Transcript};
use cstt_local::{DeviceRequest, Moonshine, Options, SileroVad, Whisper};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub(crate) fn cache_dir() -> PathBuf {
    std::env::var_os("CSTT_CACHE")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("models"))
}

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

fn options(args: &[String]) -> Options {
    let device: DeviceRequest = arg(args, "--device")
        .unwrap_or_else(|| "cpu".into())
        .parse()
        .expect("device");
    Options::default()
        .device(device)
        .threads(arg(args, "--threads").and_then(|t| t.parse().ok()).unwrap_or(4))
}

fn open_model(name: &str, opts: &Options) -> Result<Box<dyn SpeechModel>, String> {
    match name {
        "moonshine-en" => Ok(Box::new(Moonshine::open(&cache_dir(), "en", opts).map_err(|e| e.to_string())?)),
        "moonshine-de" => Ok(Box::new(Moonshine::open(&cache_dir(), "de", opts).map_err(|e| e.to_string())?)),
        "whisper-tiny-en" => Ok(Box::new(Whisper::open(&cache_dir(), &["en"], opts).map_err(|e| e.to_string())?)),
        "whisper-tiny-de" => Ok(Box::new(Whisper::open(&cache_dir(), &["de"], opts).map_err(|e| e.to_string())?)),
        "whisper-tiny" => Ok(Box::new(Whisper::open(&cache_dir(), &["en", "de"], opts).map_err(|e| e.to_string())?)),
        other => Err(format!("unknown model {other}")),
    }
}

fn load_clip(p: &Path) -> Vec<f32> {
    let w = wav::read(p).expect("wav");
    cstt::audio::resample(&w.samples, w.rate)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("transcribe") => {
            let opts = options(&args);
            let t0 = Instant::now();
            let m = open_model(&args[1], &opts).expect("model");
            eprintln!("load {:.0} ms", t0.elapsed().as_secs_f64() * 1000.0);
            for f in args[2..].iter().filter(|a| !a.starts_with("--") && a.ends_with(".wav")) {
                let pcm = load_clip(Path::new(f));
                let t = Instant::now();
                let tr: Transcript = m.transcribe(&pcm, None).expect("transcribe");
                let dt = t.elapsed().as_secs_f64();
                println!(
                    "{f}\t{:.2}s audio\t{:.0} ms\tlogprob {:.2}\t{}",
                    pcm.len() as f64 / 16000.0,
                    dt * 1000.0,
                    tr.mean_logprob(),
                    tr.text
                );
            }
        }
        Some("wer") => wer(&args),
        Some("listen") => listen(&args),
        Some("cmd") => cmd(&args),
        _ => eprintln!("usage: cstt-eval transcribe <model> <wav>... | wer <model> <set> [--n N] [--snr dB] [--out file]"),
    }
}

/// Peak resident memory of this process in MiB (VmHWM).
fn peak_rss_mib() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok())
        })
        .map_or(0.0, |kb| kb / 1024.0)
}

fn wer(args: &[String]) {
    let opts = options(args);
    let model_name = &args[1];
    let set_name = &args[2];
    let n: usize = arg(args, "--n").and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    let snr: Option<f32> = arg(args, "--snr").and_then(|v| v.parse().ok());
    let clips = sets::fleurs(set_name, n);
    let t0 = Instant::now();
    let model = open_model(model_name, &opts).expect("model");
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let noises = snr.map(|_| noise::load_all());
    let (mut errors, mut words) = (0usize, 0usize);
    let (mut audio_s, mut proc_s) = (0.0f64, 0.0f64);
    let mut rows = Vec::new();
    for (i, c) in clips.iter().enumerate() {
        let mut pcm = load_clip(&c.path);
        if let (Some(snr), Some(nz)) = (snr, &noises) {
            pcm = noise::mix(&pcm, &nz[i % nz.len()].1, snr, i as u64);
        }
        let t = Instant::now();
        let tr = model.transcribe(&pcm, c.lang.as_deref()).expect("transcribe");
        let dt = t.elapsed().as_secs_f64();
        let (e, w) = cstt::text::wer(&c.reference, &tr.text);
        errors += e;
        words += w;
        audio_s += pcm.len() as f64 / 16000.0;
        proc_s += dt;
        rows.push(serde_json::json!({
            "id": c.id, "ref": c.reference, "hyp": tr.text, "errors": e, "words": w,
            "audio_s": pcm.len() as f64 / 16000.0, "ms": dt * 1000.0,
            "logprob": tr.mean_logprob(),
        }));
    }
    let summary = serde_json::json!({
        "model": model_name, "set": set_name, "snr_db": snr, "clips": clips.len(),
        "wer": errors as f64 / words.max(1) as f64, "errors": errors, "words": words,
        "audio_s": audio_s, "proc_s": proc_s, "rtf": proc_s / audio_s.max(1e-9),
        "load_ms": load_ms, "peak_rss_mib": peak_rss_mib(), "device": opts.device.label(),
        "threads": opts.threads,
    });
    println!("{summary}");
    if let Some(out) = arg(args, "--out") {
        let doc = serde_json::json!({"summary": summary, "clips": rows});
        std::fs::create_dir_all(Path::new(&out).parent().unwrap_or(Path::new("."))).ok();
        std::fs::write(out, serde_json::to_string_pretty(&doc).unwrap()).unwrap();
    }
}

fn default_commands() -> cstt::CommandSet {
    cstt::CommandSet::new()
        .command("next", &["next slide", "next", "go forward", "forward"], Some("en"))
        .command("back", &["previous slide", "go back", "back", "backward"], Some("en"))
        .command("zoom_in", &["zoom in"], Some("en"))
        .command("zoom_out", &["zoom out"], Some("en"))
        .command("stop", &["stop"], Some("en"))
        .command("next", &["weiter", "nächste Folie", "nächste", "vor"], Some("de"))
        .command("back", &["zurück", "vorherige Folie", "vorherige"], Some("de"))
        .command("zoom_in", &["hineinzoomen", "vergrößern"], Some("de"))
        .command("zoom_out", &["herauszoomen", "verkleinern"], Some("de"))
        .command("stop", &["stopp", "halt"], Some("de"))
}

/// Stream wav files through the whole pipeline and print the events.
fn listen(args: &[String]) {
    let opts = options(args);
    let cache = cache_dir();
    let vad = SileroVad::open(&cache).expect("silero");
    let models: Vec<Box<dyn SpeechModel>> = vec![
        Box::new(Moonshine::open(&cache, "en", &opts).expect("en")),
        Box::new(Moonshine::open(&cache, "de", &opts).expect("de")),
    ];
    let mut l = cstt::Listener::new(Box::new(vad), models, cstt::ListenerOptions::default()).with_commands(default_commands());
    for f in args[1..].iter().filter(|a| a.ends_with(".wav")) {
        let w = wav::read(Path::new(f)).expect("wav");
        println!("== {f} ({:.1}s at {} Hz)", w.samples.len() as f64 / w.rate as f64, w.rate);
        let mut pos = 0usize;
        let chunk = (w.rate / 10) as usize;
        let mut silence = vec![0.0f32; w.rate as usize];
        let mut all = w.samples.clone();
        all.append(&mut silence);
        while pos < all.len() {
            let end = (pos + chunk).min(all.len());
            let t = pos as f64 / w.rate as f64;
            for e in l.push(&all[pos..end], w.rate).expect("push") {
                println!("{t:6.2}s {e:?}");
            }
            pos = end;
        }
        for e in l.flush().expect("flush") {
            println!("flush {e:?}");
        }
    }
}

/// `cmd <pipeline> <set> [--snr dB] [--n per-class] [--out file]`
fn cmd(args: &[String]) {
    let opts = options(args);
    let pipeline = &args[1];
    let set = &args[2];
    let snr: Option<f32> = arg(args, "--snr").and_then(|v| v.parse().ok());
    let n: usize = arg(args, "--n").and_then(|v| v.parse().ok()).unwrap_or(100);
    let (items, commands) = match set.as_str() {
        "speech-commands" => (cmdeval::speech_commands(n), cmdeval::words_commands()),
        other => panic!("unknown set {other}"),
    };
    let t0 = Instant::now();
    let mut l = cmdeval::listener(pipeline, &opts, commands);
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t1 = Instant::now();
    let results = cmdeval::run(&mut l, &items, snr);
    let wall = t1.elapsed().as_secs_f64();
    let thresholds = [0.0f32, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
    let scores: Vec<_> = thresholds.iter().map(|&t| cmdeval::score(&results, t)).collect();
    for s in &scores {
        println!(
            "thr {:.1}: correct {}/{} wrong {} missed {} | false alarms {}/{}",
            s.threshold, s.correct, s.positives, s.wrong, s.missed, s.false_alarms, s.negatives
        );
    }
    let mut ms: Vec<f64> = results.iter().filter(|r| r.utterances > 0).map(|r| r.processing_ms).collect();
    ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pct = |p: f64| ms.get(((ms.len() as f64 - 1.0) * p) as usize).copied().unwrap_or(0.0);
    println!("processing after end of speech: median {:.0} ms, p95 {:.0} ms, max {:.0} ms ({} utterances); wall {:.1}s, load {:.0} ms, peak rss {:.0} MiB",
        pct(0.5), pct(0.95), pct(1.0), ms.len(), wall, load_ms, peak_rss_mib());
    if let Some(out) = arg(args, "--out") {
        let doc = serde_json::json!({
            "pipeline": pipeline, "set": set, "snr_db": snr, "scores": scores, "items": results,
            "processing_ms": {"median": pct(0.5), "p95": pct(0.95), "max": pct(1.0)},
            "load_ms": load_ms, "peak_rss_mib": peak_rss_mib(), "device": opts.device.label(), "threads": opts.threads,
        });
        std::fs::create_dir_all(Path::new(&out).parent().unwrap_or(Path::new("."))).ok();
        std::fs::write(out, serde_json::to_string_pretty(&doc).unwrap()).unwrap();
    }
}
