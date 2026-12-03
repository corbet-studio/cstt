// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! Measurement tool for cstt: see `docs/MEASUREMENTS.md` for what it produced.

mod cmdeval;
mod noise;
mod page;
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
    Options::default().device(device).threads(
        arg(args, "--threads")
            .and_then(|t| t.parse().ok())
            .unwrap_or(4),
    )
}

fn open_model(name: &str, opts: &Options) -> Result<Box<dyn SpeechModel>, String> {
    let e = |e: cstt::Error| e.to_string();
    let ms = |l: &str| -> Result<Box<dyn SpeechModel>, String> {
        let m = Moonshine::open(&cache_dir(), l, opts).map_err(e)?;
        eprintln!("{}", m.selection().why());
        Ok(Box::new(m))
    };
    let wh = |l: &[&str]| -> Result<Box<dyn SpeechModel>, String> {
        let m = Whisper::open(&cache_dir(), l, opts).map_err(e)?;
        eprintln!("{}", m.selection().why());
        Ok(Box::new(m))
    };
    match name {
        "moonshine-en" => ms("en"),
        "moonshine-de" => ms("de"),
        "whisper-tiny-en" => wh(&["en"]),
        "whisper-tiny-de" => wh(&["de"]),
        "whisper-tiny" => wh(&["en", "de"]),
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
            for f in args[2..]
                .iter()
                .filter(|a| !a.starts_with("--") && a.ends_with(".wav"))
            {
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
        Some("mic") => mic(&args),
        Some("score") => score(&args),
        Some("page") => page::build(
            &options(&args),
            Path::new(&arg(&args, "--out").unwrap_or_else(|| "out/listen".into())),
        ),
        Some("fetch") => fetch(&args),
        _ => eprintln!(
            "usage: cstt-eval transcribe <model> <wav>... | wer <model> <set> [--n N] [--snr dB] [--out file]"
        ),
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
    let n: usize = arg(args, "--n")
        .and_then(|v| v.parse().ok())
        .unwrap_or(usize::MAX);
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
        let tr = model
            .transcribe(&pcm, c.lang.as_deref())
            .expect("transcribe");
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
        .command(
            "next",
            &["next slide", "next", "go forward", "forward"],
            Some("en"),
        )
        .command(
            "back",
            &["previous slide", "go back", "back", "backward"],
            Some("en"),
        )
        .command("zoom_in", &["zoom in"], Some("en"))
        .command("zoom_out", &["zoom out"], Some("en"))
        .command("stop", &["stop"], Some("en"))
        .command(
            "next",
            &["weiter", "nächste Folie", "nächste", "vor"],
            Some("de"),
        )
        .command(
            "back",
            &["zurück", "vorherige Folie", "vorherige"],
            Some("de"),
        )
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
    let mut l = cstt::Listener::new(Box::new(vad), models, cstt::ListenerOptions::default())
        .with_commands(default_commands());
    for f in args[1..].iter().filter(|a| a.ends_with(".wav")) {
        let w = wav::read(Path::new(f)).expect("wav");
        println!(
            "== {f} ({:.1}s at {} Hz)",
            w.samples.len() as f64 / w.rate as f64,
            w.rate
        );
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
        "synthetic" => cmdeval::synthetic(),
        "phrases-en" => cmdeval::phrases_en(),
        "mswc-de" => (cmdeval::mswc_de(n), cmdeval::german_words_commands()),
        "speech-commands" => (cmdeval::speech_commands(n), cmdeval::words_commands()),
        "stream-en" | "stream-de" => {
            let commands = default_commands();
            let minutes: f64 = arg(args, "--minutes")
                .and_then(|v| v.parse().ok())
                .unwrap_or(5.0);
            (
                cmdeval::speech_stream(&set[7..], minutes, &commands),
                commands,
            )
        }
        "noise" => (
            cmdeval::noise_only(
                arg(args, "--minutes")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(3.0),
            ),
            default_commands(),
        ),
        other => panic!("unknown set {other}"),
    };
    let t0 = Instant::now();
    let mut l = cmdeval::listener(pipeline, &opts, commands);
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t1 = Instant::now();
    let results = cmdeval::run(&mut l, &items, snr);
    let wall = t1.elapsed().as_secs_f64();
    let thresholds = [0.0f32, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
    if set.starts_with("stream") || set == "noise" {
        for r in &results {
            let audio_min = r.audio_s / 60.0;
            println!(
                "{}: {:.1} min, {} utterances, {} command fires (confidence {:?}); heard when fired: {:?}",
                r.id,
                audio_min,
                r.utterances,
                r.all_fires.len(),
                r.all_fires
                    .iter()
                    .map(|f| (f.confidence * 100.0).round() / 100.0)
                    .collect::<Vec<_>>(),
                r.all_fires
                    .iter()
                    .map(|f| f.heard.clone())
                    .collect::<Vec<_>>()
            );
        }
    }
    let scores: Vec<_> = thresholds
        .iter()
        .map(|&t| cmdeval::score(&results, t))
        .collect();
    for s in &scores {
        println!(
            "thr {:.1}: correct {}/{} wrong {} missed {} | false alarms {}/{}",
            s.threshold, s.correct, s.positives, s.wrong, s.missed, s.false_alarms, s.negatives
        );
    }
    let mut ms: Vec<f64> = results
        .iter()
        .filter(|r| r.utterances > 0)
        .map(|r| r.processing_ms)
        .collect();
    ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pct = |p: f64| {
        ms.get(((ms.len() as f64 - 1.0) * p) as usize)
            .copied()
            .unwrap_or(0.0)
    };
    println!(
        "processing after end of speech: median {:.0} ms, p95 {:.0} ms, max {:.0} ms ({} utterances); wall {:.1}s, load {:.0} ms, peak rss {:.0} MiB",
        pct(0.5),
        pct(0.95),
        pct(1.0),
        ms.len(),
        wall,
        load_ms,
        peak_rss_mib()
    );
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

/// Try it with your own microphone: `cstt-eval mic [--device auto|cpu|gpu]`.
fn mic(args: &[String]) {
    let opts = options(args);
    let cache = cache_dir();
    let vad = SileroVad::open(&cache).unwrap_or_else(|e| panic!("{e}"));
    let models: Vec<Box<dyn SpeechModel>> = vec![
        Box::new(Moonshine::open(&cache, "en", &opts).unwrap_or_else(|e| panic!("{e}"))),
        Box::new(Moonshine::open(&cache, "de", &opts).unwrap_or_else(|e| panic!("{e}"))),
    ];
    let lo = cstt::ListenerOptions {
        partials: true,
        ..Default::default()
    };
    let mut l = cstt::Listener::new(Box::new(vad), models, lo).with_commands(default_commands());
    let mic = cstt_mic::Microphone::open_default().unwrap_or_else(|e| panic!("{e}"));
    eprintln!(
        "listening on {:?} at {} Hz; commands: next/back/zoom in/zoom out/stop, weiter/zurück/...; Ctrl-C ends",
        mic.device_name(),
        mic.sample_rate()
    );
    let r = mic.run(&mut l, |e| {
        match e {
            cstt::Event::SpeechStarted => eprintln!("..."),
            cstt::Event::Partial(t) => eprintln!("  [{}]", t.text),
            cstt::Event::Command(c) => println!(
                "COMMAND {} (heard {:?}, confidence {:.2}, {} ms after the end of speech)",
                c.command.name,
                c.command.heard,
                c.command.confidence,
                c.processing.as_millis()
            ),
            cstt::Event::Utterance(u) => println!("heard ({}): {}", u.model, u.transcript.text),
            cstt::Event::SpeechEnded { .. } => {}
        }
        true
    });
    if let Err(e) = r {
        eprintln!("{e}");
    }
}

/// Download the models of the default selection into the cache (the one call
/// that uses the network; running this command is the consent).
fn fetch(args: &[String]) {
    let mut models = cstt_local::Models::new(cache_dir());
    if args.iter().any(|a| a == "--whisper") {
        models = models.engine(cstt_local::Engine::Whisper);
    }
    eprintln!(
        "downloading {:.1} MiB into {}",
        models.size().unwrap() as f64 / 1048576.0,
        cache_dir().display()
    );
    models.download().unwrap_or_else(|e| panic!("{e}"));
    eprintln!("done");
}

/// `score <model> <phrases separated by |> <wav>...`: the transcript and the
/// probability of each phrase.
fn score(args: &[String]) {
    let opts = options(args);
    let m = open_model(&args[1], &opts).expect("model");
    let phrases: Vec<String> = args[2].split('|').map(str::to_string).collect();
    for f in args[3..].iter().filter(|a| a.ends_with(".wav")) {
        let pcm = load_clip(Path::new(f));
        let t = Instant::now();
        let mut s = m.session(None).expect("session");
        s.accept(&pcm).expect("accept");
        let (tr, p) = s.finish_scored(&phrases).expect("finish");
        let probs: Vec<String> = phrases
            .iter()
            .zip(p.unwrap_or_default())
            .map(|(ph, v)| format!("{ph}={v:.3}"))
            .collect();
        println!(
            "{f}\t{:.0} ms\t{:?}\t{}",
            t.elapsed().as_secs_f64() * 1000.0,
            tr.text,
            probs.join(" ")
        );
        println!(
            "   tokens: {:?}",
            tr.tokens
                .iter()
                .map(|t| format!("{:?}:{:.2}", t.text, t.logprob))
                .collect::<Vec<_>>()
        );
    }
}
