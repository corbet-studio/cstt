// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! The README's ten lines, as a program: reads a mono 16 kHz WAV file given on
//! the command line, streams it in chunks and prints commands. The models must
//! be in `$CSTT_CACHE` (default `models`); `cstt-eval fetch` puts them there.

use cstt::{CommandSet, Event, ListenerOptions};
use cstt_local::{Models, Options};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cache = std::env::var("CSTT_CACHE").unwrap_or_else(|_| "models".into());
    let models = Models::new(cache);
    if !models.is_cached()? {
        eprintln!(
            "models missing: run `cargo run -p cstt-eval -- fetch` (downloads {:.0} MiB)",
            models.size()? as f64 / 1048576.0
        );
        return Ok(());
    }
    let commands = CommandSet::new()
        .command("next", &["next slide", "next"], Some("en"))
        .command("next", &["weiter", "nächste Folie"], Some("de"))
        .command("back", &["go back", "previous slide"], Some("en"))
        .command("back", &["zurück"], Some("de"));
    let mut listener = models
        .listener(&Options::default(), ListenerOptions::default())?
        .with_commands(commands);
    for path in std::env::args().skip(1) {
        let bytes = std::fs::read(&path)?;
        // 44-byte header, 16-bit mono PCM at 16 kHz.
        let pcm: Vec<i16> = bytes[44..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| i16::from_le_bytes(*b))
            .collect();
        let mut events = Vec::new();
        for chunk in pcm.chunks(1600) {
            events.extend(listener.push_i16(chunk, 16_000, 1)?);
        }
        events.extend(listener.flush()?);
        for event in events {
            if let Event::Command(c) = event {
                println!("{path}: {} ({:.2})", c.command.name, c.command.confidence);
            }
        }
    }
    Ok(())
}
