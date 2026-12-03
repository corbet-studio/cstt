// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! The listening page: `out/listen/index.html`, one file with the audio
//! inside (no external resources), built from the results in `out/results`.

use crate::{cmdeval, noise, sets, wav};
use cstt::SpeechModel;
use serde_json::Value;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub fn base64(d: &[u8]) -> String {
    let mut o = String::with_capacity(d.len() * 4 / 3 + 4);
    for c in d.chunks(3) {
        let n = (c[0] as u32) << 16
            | (*c.get(1).unwrap_or(&0) as u32) << 8
            | *c.get(2).unwrap_or(&0) as u32;
        o.push(B64[(n >> 18) as usize & 63] as char);
        o.push(B64[(n >> 12) as usize & 63] as char);
        o.push(if c.len() > 1 {
            B64[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        o.push(if c.len() > 2 {
            B64[n as usize & 63] as char
        } else {
            '='
        });
    }
    o
}

fn esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

struct Clip {
    title: String,
    source: String,
    lang: &'static str,
    reference: Option<String>,
    pcm: Vec<f32>,
    /// Command set to test (words), if this is a command clip.
    expect: Option<String>,
    words: bool,
}

fn short_fleurs(lang: &str, take: &[usize], snr: Option<f32>, label: &str) -> Vec<Clip> {
    let all: Vec<_> = sets::fleurs(&format!("fleurs-{lang}"), usize::MAX)
        .into_iter()
        .map(|c| {
            let w = wav::read(&c.path).expect("wav");
            (c, cstt::audio::resample(&w.samples, w.rate))
        })
        .filter(|(_, p)| (4.0..8.5).contains(&(p.len() as f32 / 16000.0)))
        .collect();
    let stride = (all.len() / (take.len().max(1) * 2)).max(1);
    let nz = snr.map(|_| noise::load_all());
    take.iter()
        .enumerate()
        .map(|(k, &i)| {
            let (c, pcm) = &all[(i * stride) % all.len()];
            let pcm = match (&nz, snr) {
                (Some(n), Some(s)) => noise::mix(pcm, &n[1].1, s, 11 + k as u64),
                _ => pcm.clone(),
            };
            Clip {
                title: format!(
                    "{} sentence{}",
                    if lang == "en" { "English" } else { "German" },
                    label
                ),
                source: format!(
                    "FLEURS test {} (Google, CC BY 4.0){}",
                    c.id,
                    if snr.is_some() {
                        " + DEMAND cafeteria noise (CC BY 4.0)"
                    } else {
                        ""
                    }
                ),
                lang: if lang == "en" { "en" } else { "de" },
                reference: Some(c.reference.clone()),
                pcm,
                expect: None,
                words: false,
            }
        })
        .collect()
}

fn word_clip(
    dir: &str,
    idx: usize,
    lang: &'static str,
    expect: &str,
    root: &str,
    src: &str,
) -> Option<Clip> {
    let mut files: Vec<_> = std::fs::read_dir(Path::new(root).join(dir))
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "wav"))
        .collect();
    files.sort();
    let p = files.get(idx)?;
    let w = wav::read(p).ok()?;
    Some(Clip {
        title: format!("Spoken command word \"{expect}\""),
        source: format!("{src}, {}", p.file_name()?.to_string_lossy()),
        lang,
        reference: Some(expect.to_string()),
        pcm: cstt::audio::resample(&w.samples, w.rate),
        expect: Some(expect.to_string()),
        words: lang == "en",
    })
}

fn clips() -> Vec<Clip> {
    let mut v = Vec::new();
    v.extend(short_fleurs("en", &[1, 4, 7], None, ""));
    v.extend(short_fleurs("de", &[1, 4, 7], None, ""));
    v.extend(short_fleurs(
        "en",
        &[10],
        Some(5.0),
        " in a cafeteria at 5 dB",
    ));
    v.extend(short_fleurs(
        "de",
        &[10],
        Some(5.0),
        " in a cafeteria at 5 dB",
    ));
    let sc = "data/speech_commands/test";
    let scs = "Speech Commands v0.02 test (Warden 2018, CC BY 4.0)";
    v.extend(word_clip("stop", 7, "en", "stop", sc, scs));
    v.extend(word_clip("up", 9, "en", "up", sc, scs));
    let mw = "data/mswc-de/wav";
    let mws = "Multilingual Spoken Words, German test (MLCommons, CC BY 4.0; Common Voice, CC0)";
    v.extend(word_clip("weiter", 5, "de", "weiter", mw, mws));
    v.extend(word_clip("zurück", 5, "de", "zurück", mw, mws));
    v
}

fn pct(x: f64) -> String {
    format!("{:.1}&nbsp;%", x * 100.0)
}

fn read(p: &str) -> Option<Value> {
    serde_json::from_str(&std::fs::read_to_string(p).ok()?).ok()
}

fn wer_cell(model: &str, lang: &str, cond: &str) -> String {
    match read(&format!("out/results/wer-{model}-{lang}-{cond}.json")) {
        Some(v) => pct(v["summary"]["wer"].as_f64().unwrap_or(f64::NAN)),
        None => "&ndash;".into(),
    }
}

fn wer_meta(model: &str, lang: &str) -> Option<Value> {
    read(&format!("out/results/wer-{model}-{lang}-clean.json")).map(|v| v["summary"].clone())
}

/// (correct, positives, missed, wrong, false alarms, negatives) at a confidence.
fn cmd_counts(
    set: &str,
    pipe: &str,
    cond: &str,
    thr: f64,
) -> Option<(u64, u64, u64, u64, u64, u64)> {
    let v = read(&format!("out/results/cmd-{set}-{pipe}-{cond}.json"))?;
    let s = v["scores"]
        .as_array()?
        .iter()
        .find(|s| (s["threshold"].as_f64().unwrap_or(9.0) - thr).abs() < 1e-6)?;
    let g = |k: &str| s[k].as_u64().unwrap_or(0);
    Some((
        g("correct"),
        g("positives"),
        g("missed"),
        g("wrong"),
        g("false_alarms"),
        g("negatives"),
    ))
}

fn cmd_cell(set: &str, pipe: &str, cond: &str, thr: f64) -> String {
    match cmd_counts(set, pipe, cond, thr) {
        Some((c, p, _m, w, fa, n)) => format!(
            "{:.0}&nbsp;% / {}&nbsp;wrong / {}&nbsp;of&nbsp;{}",
            100.0 * c as f64 / p.max(1) as f64,
            w,
            fa,
            n
        ),
        None => "&ndash;".into(),
    }
}

fn stream_cell(set: &str, pipe: &str, cond: &str) -> String {
    match read(&format!("out/results/cmd-{set}-{pipe}-{cond}.json")) {
        Some(v) => {
            let it = &v["items"][0];
            let fires = fires_at(it, 0.6);
            format!(
                "{} in {:.1}&nbsp;min",
                fires,
                it["audio_s"].as_f64().unwrap_or(0.0) / 60.0
            )
        }
        None => "&ndash;".into(),
    }
}

/// Commands that fired at or above `thr` confidence in one item.
fn fires_at(it: &Value, thr: f64) -> usize {
    it["all_fires"].as_array().map_or(0, |a| {
        a.iter()
            .filter(|f| f["confidence"].as_f64().unwrap_or(0.0) >= thr)
            .count()
    })
}

fn latency(pipe: &str) -> String {
    let mut v = Vec::new();
    for set in ["speech-commands", "mswc-de"] {
        if let Some(r) = read(&format!("out/results/cmd-{set}-{pipe}-clean.json")) {
            v.push((
                r["processing_ms"]["median"].as_f64().unwrap_or(0.0),
                r["processing_ms"]["p95"].as_f64().unwrap_or(0.0),
            ));
        }
    }
    if v.is_empty() {
        return "&ndash;".into();
    }
    let m = v.iter().map(|x| x.0).sum::<f64>() / v.len() as f64;
    let p = v.iter().map(|x| x.1).fold(0.0, f64::max);
    format!("{m:.0}&nbsp;ms median, {p:.0}&nbsp;ms p95")
}

pub fn build(opts: &cstt_local::Options, out: &Path) {
    std::fs::create_dir_all(out).unwrap();
    let cache = crate::cache_dir();
    let ms_en = cstt_local::Moonshine::open(&cache, "en", opts).expect("moonshine en");
    let ms_de = cstt_local::Moonshine::open(&cache, "de", opts).expect("moonshine de");
    let wh = cstt_local::Whisper::open(&cache, &["en", "de"], opts).expect("whisper");
    let mut rows = String::new();
    for (i, c) in clips().iter().enumerate() {
        let ms: &dyn SpeechModel = if c.lang == "en" { &ms_en } else { &ms_de };
        let t0 = std::time::Instant::now();
        let a = ms.transcribe(&c.pcm, None).expect("ms");
        let ta = t0.elapsed();
        let t1 = std::time::Instant::now();
        let b = wh.transcribe(&c.pcm, Some(c.lang)).expect("wh");
        let tb = t1.elapsed();
        let wav_b64 = base64(&wav::encode(&c.pcm, 16000));
        let secs = c.pcm.len() as f32 / 16000.0;
        let mut verdict = |_: &str| String::new();
        let _ = &mut verdict;
        let reference = c.reference.clone().unwrap_or_default();
        let cell = |t: &cstt::Transcript, took: std::time::Duration, who: &str| {
            let (e, w) = cstt::text::wer(&reference, &t.text);
            let cls = if e == 0 { "ok" } else { "bad" };
            let mut s = format!(
                "<td class=\"{cls}\"><div class=\"heard\">{}</div><div class=\"meta\">{}: {e} of {w} words wrong, {:.0}&nbsp;ms</div>",
                if t.text.is_empty() {
                    "<i>nothing</i>".to_string()
                } else {
                    esc(&t.text)
                },
                who,
                took.as_secs_f64() * 1000.0
            );
            if c.expect.is_some() {
                let set = if c.words {
                    cmdeval::words_commands()
                } else {
                    cmdeval::german_words_commands()
                };
                let m = set.best_match(t, cstt::MatchOptions::default());
                match m {
                    Some(m) if Some(&m.name) == c.expect.as_ref() => write!(
                        s,
                        "<div class=\"meta\">command <b>{}</b>, confidence {:.2}</div>",
                        esc(&m.name),
                        m.confidence
                    )
                    .unwrap(),
                    Some(m) => write!(
                        s,
                        "<div class=\"meta\">wrong command {}, confidence {:.2}</div>",
                        esc(&m.name),
                        m.confidence
                    )
                    .unwrap(),
                    None => s.push_str("<div class=\"meta\">no command</div>"),
                }
            }
            s.push_str("</td>");
            s
        };
        let _ = write!(
            rows,
            "<tr><td class=\"clip\"><b>{}. {}</b><div class=\"meta\">{:.1}&nbsp;s &middot; {}</div><audio controls preload=\"none\" src=\"data:audio/wav;base64,{wav_b64}\"></audio><div class=\"ref\">says: {}</div></td>{}{}</tr>",
            i + 1,
            esc(&c.title),
            secs,
            esc(&c.source),
            esc(&reference),
            cell(&a, ta, "Moonshine"),
            cell(&b, tb, "Whisper"),
        );
        eprintln!("clip {} done", i + 1);
    }
    let html = page_html(&rows, &ms_en, &ms_de);
    std::fs::write(out.join("index.html"), html).unwrap();
    std::fs::write(out.join("try.html"), try_html()).unwrap();
}

fn sizes() -> (f64, f64, f64, f64) {
    let m = |b: u64| b as f64 / 1048576.0;
    (
        m(cstt_local::moonshine::PACK_EN.size()),
        m(cstt_local::moonshine::PACK_DE.size()),
        m(cstt_local::whisper::PACK.size()),
        m(cstt_local::silero::PACK.size()),
    )
}

const CSS: &str = "body{font:15px/1.45 system-ui,sans-serif;margin:0 auto;max-width:1180px;padding:16px;background:#fff;color:#1a1a1a}\
h1{font-size:1.5em}h2{margin-top:1.8em;font-size:1.2em}table{border-collapse:collapse;width:100%;margin:.6em 0}\
th,td{border:1px solid #ccc;padding:6px 8px;vertical-align:top;text-align:left}th{background:#f2f2f2}\
.meta{font-size:12px;color:#555}.ref{font-size:13px;margin-top:4px;color:#333}.heard{font-size:15px}\
td.ok{background:#eef8ee}td.bad{background:#fdf0ee}audio{width:100%;margin-top:4px}code,pre{background:#f4f4f4;padding:1px 4px;border-radius:3px}\
pre{padding:8px;overflow:auto}.note{background:#fff8e0;border:1px solid #e6d28a;padding:8px 10px;margin:.8em 0}\
@media (prefers-color-scheme:dark){body{background:#17181a;color:#e6e6e6}th{background:#26282b}th,td{border-color:#444}\
td.ok{background:#1d2b1d}td.bad{background:#33201d}code,pre{background:#26282b}.meta{color:#aaa}.ref{color:#ccc}.note{background:#322c14;border-color:#6b5d20}}";

fn page_html(rows: &str, _en: &cstt_local::Moonshine, _de: &cstt_local::Moonshine) -> String {
    let (en, de, wh, si) = sizes();
    let wer = |m: &str, l: &str| {
        format!(
            "{} / {} / {}",
            wer_cell(m, l, "clean"),
            wer_cell(m, l, "15"),
            wer_cell(m, l, "5")
        )
    };
    let rtf = |m: &str, l: &str| {
        wer_meta(m, l).map_or("&ndash;".into(), |s| {
            format!("{:.3}", s["rtf"].as_f64().unwrap_or(0.0))
        })
    };
    let load = |m: &str, l: &str| {
        wer_meta(m, l).map_or("&ndash;".into(), |s| {
            format!("{:.0}&nbsp;ms", s["load_ms"].as_f64().unwrap_or(0.0))
        })
    };
    let rss = |m: &str, l: &str| {
        wer_meta(m, l).map_or("&ndash;".into(), |s| {
            format!("{:.0}&nbsp;MiB", s["peak_rss_mib"].as_f64().unwrap_or(0.0))
        })
    };
    let mut h = String::new();
    write!(h, "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><title>cstt: listen</title><style>{CSS}</style></head><body>").unwrap();
    h.push_str("<h1>cstt: speech to text, the candidates side by side</h1>");
    h.push_str("<p>Two small models fit the 64&nbsp;MiB bar and cover English and German: <b>Moonshine Tiny Streaming</b> (one model per language, streams while the person talks) and <b>Whisper Tiny</b> (one model for both, waits for the end). Below: what they are, how many mistakes they make, and twelve clips to hear and read for yourself. Everything on this page was measured on the build machine on 4 CPU threads (a shared machine; times are indicative).</p>");
    h.push_str("<div class=\"note\"><b>How to read the numbers.</b> Real, recorded human speech from public test sets (no recording of you exists), except the row marked <b>synthetic</b>, where the phrases of the slide commands in both languages were spoken by the voices of the sibling library <code>ctts</code>; synthetic speech is clean and regular and therefore easier, so read those numbers as a ceiling. Word error rate: wrong, missing and extra words divided by the words spoken; case and punctuation do not count, but a number written as &ldquo;100%&rdquo; against &ldquo;one hundred percent&rdquo; does, for both models alike. Noise is DEMAND kitchen and cafeteria recordings mixed in at 15&nbsp;dB and 5&nbsp;dB speech-to-noise ratio (5&nbsp;dB is a loud room).</div>");
    h.push_str("<h2>The candidates</h2><table><tr><th></th><th>Moonshine Tiny Streaming</th><th>Whisper Tiny</th></tr>");
    let _ = write!(
        h,
        "<tr><th>Size on disk</th><td>English {en:.1}&nbsp;MiB, German {de:.1}&nbsp;MiB (both {:.1}&nbsp;MiB)</td><td>{wh:.1}&nbsp;MiB for all its languages</td></tr>",
        en + de
    );
    let _ = write!(
        h,
        "<tr><th>Voice activity detector (both)</th><td colspan=\"2\">Silero VAD v5, {si:.1}&nbsp;MiB, MIT</td></tr>"
    );
    h.push_str("<tr><th>Languages</th><td>English and German from the maker (also Spanish, Japanese, Mandarin, Arabic, Vietnamese, Tagalog)</td><td>99 languages, German weak</td></tr>");
    h.push_str("<tr><th>Licence of the weights</th><td>MIT</td><td>MIT</td></tr>");
    h.push_str("<tr><th>Streams while speaking</th><td>yes: the audio is processed as it arrives</td><td>no: everything happens after the end of the phrase, on a 30&nbsp;s window</td></tr>");
    let _ = write!(
        h,
        "<tr><th>Load time</th><td>{} (English), {} (German)</td><td>{}</td></tr>",
        load("moonshine-en", "en"),
        load("moonshine-de", "de"),
        load("whisper-tiny", "en")
    );
    let _ = write!(
        h,
        "<tr><th>Speed, CPU 4 threads (time per second of audio; below 1 is faster than real time)</th><td>{} (English), {} (German)</td><td>{} (English), {} (German)</td></tr>",
        rtf("moonshine-en", "en"),
        rtf("moonshine-de", "de"),
        rtf("whisper-tiny", "en"),
        rtf("whisper-tiny", "de")
    );
    let _ = write!(
        h,
        "<tr><th>Peak memory in the test run</th><td>{} / {}</td><td>{} / {}</td></tr>",
        rss("moonshine-en", "en"),
        rss("moonshine-de", "de"),
        rss("whisper-tiny", "en"),
        rss("whisper-tiny", "de")
    );
    let _ = write!(
        h,
        "<tr><th>Word error rate, English (clean / 15&nbsp;dB / 5&nbsp;dB noise)</th><td>{}</td><td>{}</td></tr>",
        wer("moonshine-en", "en"),
        wer("whisper-tiny", "en")
    );
    let _ = write!(
        h,
        "<tr><th>Word error rate, German (clean / 15&nbsp;dB / 5&nbsp;dB noise)</th><td>{}</td><td>{}</td></tr>",
        wer("moonshine-de", "de"),
        wer("whisper-tiny", "de")
    );
    let _ = write!(
        h,
        "<tr><th>Wait after the end of a phrase until the command is known (on top of the 0.22&nbsp;s of silence that ends a phrase)</th><td>{}</td><td>{}</td></tr>",
        latency("moonshine"),
        latency("whisper")
    );
    h.push_str("</table>");
    h.push_str("<h2>Spoken commands</h2><p>The whole pipeline (voice activity detection, both languages listened to at once, matching the words against the command list) on recorded single words. Each cell: commands recognised correctly / recognised as the wrong command / false alarms on ordinary or other words (count of the negative clips). A command fires only at confidence 0.6 or above.</p><table>");
    h.push_str("<tr><th>Test</th><th>Moonshine clean</th><th>Moonshine 15&nbsp;dB</th><th>Moonshine 5&nbsp;dB</th><th>Whisper clean</th><th>Whisper 15&nbsp;dB</th><th>Whisper 5&nbsp;dB</th></tr>");
    for (label, set) in [
        (
            "<b>Synthetic</b> speech: 26 slide commands in English and German, two voices each, plus phrases that are not commands (&ldquo;louder&rdquo;, &ldquo;go to slide five&rdquo;, &ldquo;yes&rdquo;) as negatives (ctts voices)",
            "synthetic",
        ),
        (
            "English words: stop go up down left right yes no; negatives: other words and silence (Speech Commands)",
            "speech-commands",
        ),
        (
            "German words: weiter zur&uuml;ck vor nein n&auml;chste rechts; negatives: other German words (Multilingual Spoken Words)",
            "mswc-de",
        ),
        (
            "English two-word phrases &ldquo;go forward&rdquo; / &ldquo;go backward&rdquo;, spliced from single words; negatives &ldquo;go left&rdquo; etc. (a rough test: the splicing is audible)",
            "phrases-en",
        ),
    ] {
        let _ = write!(h, "<tr><th>{label}</th>");
        for pipe in ["moonshine", "whisper"] {
            for cond in ["clean", "15", "5"] {
                let _ = write!(h, "<td>{}</td>", cmd_cell(set, pipe, cond, 0.6));
            }
        }
        h.push_str("</tr>");
    }
    h.push_str("</table>");
    h.push_str("<p>Two ways of deciding that an utterance is a command, both available in the library: <b>text</b> (write down what was said, compare with the phrases) and <b>scored</b> (ask the model how likely the utterance is each phrase). The tables use Moonshine with both routes allowed (the more confident wins). Moonshine alone, clean audio, confidence 0.6:</p><table><tr><th>Test</th><th>Text route</th><th>Scored route</th><th>Both</th></tr>");
    for (label, set) in [
        ("English words", "speech-commands"),
        ("German words", "mswc-de"),
        ("English phrases (spliced)", "phrases-en"),
    ] {
        let _ = write!(h, "<tr><th>{label}</th>");
        for pipe in ["moonshine-text", "moonshine-scored", "moonshine"] {
            let _ = write!(h, "<td>{}</td>", cmd_cell(set, pipe, "clean", 0.6));
        }
        h.push_str("</tr>");
    }
    h.push_str("</table>");
    h.push_str("<h2>False alarms on talk with no command in it</h2><p>About five minutes of ordinary speech (FLEURS sentences chosen to contain none of the command phrases, joined with pauses), and three minutes each of kitchen and cafeteria noise alone, with the command list of the slide use (next slide, go back, zoom in, weiter, zur&uuml;ck, &hellip;). Cell: how many times a command fired.</p><table>");
    h.push_str("<tr><th>Stream</th><th>Moonshine clean</th><th>Moonshine 15&nbsp;dB</th><th>Moonshine 5&nbsp;dB</th><th>Whisper clean</th><th>Whisper 15&nbsp;dB</th><th>Whisper 5&nbsp;dB</th></tr>");
    for (label, set) in [("English talk", "stream-en"), ("German talk", "stream-de")] {
        let _ = write!(h, "<tr><th>{label}</th>");
        for pipe in ["moonshine", "whisper"] {
            for cond in ["clean", "15", "5"] {
                let _ = write!(h, "<td>{}</td>", stream_cell(set, pipe, cond));
            }
        }
        h.push_str("</tr>");
    }
    for (label, n) in [
        ("Kitchen noise alone", 0usize),
        ("Cafeteria noise alone (with background voices)", 1),
    ] {
        let _ = write!(h, "<tr><th>{label}</th>");
        for pipe in ["moonshine", "whisper"] {
            let cell = read(&format!("out/results/cmd-noise-{pipe}-clean.json")).map_or(
                "&ndash;".to_string(),
                |v| {
                    let it = &v["items"][n];
                    format!(
                        "{} in {:.0}&nbsp;min",
                        fires_at(it, 0.6),
                        it["audio_s"].as_f64().unwrap_or(0.0) / 60.0
                    )
                },
            );
            let _ = write!(h, "<td colspan=\"3\">{cell}</td>");
        }
        h.push_str("</tr>");
    }
    h.push_str("</table>");
    h.push_str("<h2>Twelve clips: hear them, read what each candidate heard</h2><p>Green: the candidate wrote exactly the words spoken. Red: it made a mistake, which you can compare with &ldquo;says&rdquo; under the player. The clips are taken from fixed positions in the public test sets, not picked for how they come out.</p><table><tr><th style=\"width:34%\">Clip</th><th>Moonshine Tiny Streaming</th><th>Whisper Tiny</th></tr>");
    h.push_str(rows);
    h.push_str("</table><h2>Try it yourself</h2><p>See <a href=\"try.html\">try.html</a>: the command to run on your own microphone.</p>");
    h.push_str("<h2>Sources and licences of the test material</h2><ul><li>FLEURS (Google), CC BY 4.0: English and German test sentences.</li><li>Speech Commands v0.02 (Pete Warden, Google), CC BY 4.0: English command words.</li><li>Multilingual Spoken Words Corpus (MLCommons), CC BY 4.0, built from Mozilla Common Voice (CC0): German words.</li><li>DEMAND (Thiemann, Ito, Vincent), CC BY 4.0: kitchen and cafeteria noise.</li></ul></body></html>");
    h
}

fn try_html() -> String {
    format!(
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><title>cstt: try it</title><style>{CSS}</style></head><body>\
<h1>Try cstt with your own microphone</h1>\
<div class=\"note\">There is no in-browser version of this page. The best candidate (Moonshine Tiny Streaming) can run in a browser (its makers ship a WebAssembly build and the models are plain ONNX), but that needs a JavaScript or WebAssembly port of the listener around it, which was not built, so nothing here could be tried without installing something. Your audio never leaves the machine in the terminal route below: the models run locally.</div>\
<h2>From a terminal (about 76&nbsp;MiB downloaded once, then offline)</h2>\
<pre>git clone https://git.corbet.ch/corbet-libre/cstt.git &amp;&amp; cd cstt\n\
cargo run --release -p cstt-eval -- fetch        # asks for nothing else: downloads the models into ./models, checksummed\n\
cargo run --release -p cstt-eval -- mic          # speak; Ctrl-C ends</pre>\
<p>It prints the words as you speak (in brackets), what each finished phrase was, and a line <code>COMMAND next ...</code> when you say one of: <i>next slide, next, go forward, previous slide, go back, back, zoom in, zoom out, stop</i> or <i>weiter, n&auml;chste Folie, zur&uuml;ck, vorherige Folie, hineinzoomen, herauszoomen, stopp</i>. Add <code>--device gpu</code> or <code>--device cpu</code> to choose the hardware (default: the CPU; see docs/accelerators.md).</p>\
<h2>From your own application</h2><p>See the README: about ten lines with <code>cstt-local::Models</code>, a <code>CommandSet</code> and a loop that pushes audio chunks into the listener. For a browser, the application captures audio with an <code>AudioWorklet</code> and hands the chunks to the same listener compiled to WebAssembly (the <code>cstt</code> crate builds for <code>wasm32-unknown-unknown</code>; the speech model itself would run through ONNX Runtime Web).</p>\
</body></html>"
    )
}

#[allow(dead_code)]
fn unused(_: PathBuf) {}
