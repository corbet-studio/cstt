// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! Spoken commands: a list of phrases with names, matched against what the
//! recogniser heard.
//!
//! The application declares, for each command, the phrases that mean it in as
//! many languages as it likes. A transcript is a command when (nearly) the
//! whole utterance is one of the phrases: the same words inside ordinary talk
//! are not.

use crate::model::Transcript;
use crate::text::{normalize, similarity};

#[derive(Clone, Debug, PartialEq)]
pub struct Phrase {
    pub text: String,
    /// The comparison key (see [`normalize`]).
    pub key: String,
    /// ISO 639-1 code; `None` means any language.
    pub language: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Command {
    pub name: String,
    pub phrases: Vec<Phrase>,
}

/// The commands an application listens for.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CommandSet {
    commands: Vec<Command>,
}

/// How strictly a transcript must match a phrase.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MatchOptions {
    /// Lowest character similarity (0 to 1) of the whole utterance to a
    /// phrase that counts as a match.
    pub min_similarity: f32,
    /// Words the speaker may add before or after the phrase ("okay next
    /// slide please" is 2 extra words). 0 requires the utterance to be the
    /// phrase and nothing else.
    pub extra_words: usize,
}

impl Default for MatchOptions {
    fn default() -> Self {
        MatchOptions {
            min_similarity: 0.85,
            extra_words: 0,
        }
    }
}

/// Which route found a command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatchSource {
    /// The transcript was compared with the phrase.
    Text,
    /// The model scored the phrase as a whole utterance.
    Scored,
}

/// A command heard.
#[derive(Clone, Debug, PartialEq)]
pub struct CommandMatch {
    pub source: MatchSource,
    /// The command's name, as declared.
    pub name: String,
    /// The declared phrase that matched.
    pub phrase: String,
    pub language: Option<String>,
    /// How closely the words heard equal the phrase, 0 to 1.
    pub similarity: f32,
    /// Similarity weighted by the model's own certainty (the exponential of
    /// the mean log probability of the word tokens); the number to threshold on.
    pub confidence: f32,
    /// What the recogniser wrote.
    pub heard: String,
}

impl CommandSet {
    pub fn new() -> Self {
        CommandSet::default()
    }

    /// Add phrases for the command `name` (commands of one name accumulate),
    /// all in `language` (`None` = any).
    pub fn command(mut self, name: &str, phrases: &[&str], language: Option<&str>) -> Self {
        let idx = match self.commands.iter().position(|c| c.name == name) {
            Some(i) => i,
            None => {
                self.commands.push(Command {
                    name: name.to_string(),
                    phrases: Vec::new(),
                });
                self.commands.len() - 1
            }
        };
        for p in phrases {
            let key = normalize(p);
            if key.is_empty() {
                continue;
            }
            self.commands[idx].phrases.push(Phrase {
                text: p.to_string(),
                key,
                language: language.map(str::to_string),
            });
        }
        self
    }

    pub fn is_empty(&self) -> bool {
        self.commands.is_empty()
    }

    pub fn commands(&self) -> &[Command] {
        &self.commands
    }

    /// Every phrase with its command name, for a model that wants a
    /// vocabulary.
    pub fn phrases(&self) -> impl Iterator<Item = (&str, &Phrase)> {
        self.commands
            .iter()
            .flat_map(|c| c.phrases.iter().map(move |p| (c.name.as_str(), p)))
    }

    /// The best command a transcript says, if any is close enough. Only
    /// phrases of the transcript's language (or of any language) are
    /// considered when the transcript names one.
    pub fn best_match(&self, t: &Transcript, opts: MatchOptions) -> Option<CommandMatch> {
        let heard_key = normalize(&t.text);
        if heard_key.is_empty() {
            return None;
        }
        let words: Vec<&str> = heard_key.split(' ').collect();
        let certainty = if t.tokens.is_empty() {
            1.0
        } else {
            t.content_logprob().exp().clamp(0.0, 1.0)
        };
        let mut best: Option<CommandMatch> = None;
        for (name, p) in self.phrases() {
            if let (Some(pl), Some(tl)) = (&p.language, &t.language)
                && pl != tl
            {
                continue;
            }
            let sim = span_similarity(&words, &p.key, opts.extra_words);
            if sim < opts.min_similarity {
                continue;
            }
            let m = CommandMatch {
                source: MatchSource::Text,
                name: name.to_string(),
                phrase: p.text.clone(),
                language: p.language.clone(),
                similarity: sim,
                confidence: sim * certainty,
                heard: t.text.clone(),
            };
            if best.as_ref().is_none_or(|b| m.confidence > b.confidence) {
                best = Some(m);
            }
        }
        best
    }
}

impl CommandSet {
    /// The best command given model-scored phrase probabilities: `scores`
    /// pairs an index into [`phrases`](CommandSet::phrases) with the
    /// probability the utterance reads as that phrase. Phrases of one command
    /// are alternatives, so the best phrase counts, not their sum.
    pub fn best_scored(&self, scores: &[(usize, f32)], heard: &Transcript) -> Option<CommandMatch> {
        let all: Vec<(&str, &Phrase)> = self.phrases().collect();
        let (idx, p) = scores
            .iter()
            .copied()
            .filter(|(i, _)| *i < all.len())
            .max_by(|a, b| a.1.total_cmp(&b.1))?;
        let (name, ph) = all[idx];
        Some(CommandMatch {
            source: MatchSource::Scored,
            name: name.to_string(),
            phrase: ph.text.clone(),
            language: ph.language.clone(),
            similarity: p.clamp(0.0, 1.0),
            confidence: p.clamp(0.0, 1.0),
            heard: heard.text.clone(),
        })
    }
}

/// Similarity of a phrase key to the words heard, allowing up to `extra`
/// words to be dropped from the ends of what was heard (each costs 5 %).
fn span_similarity(words: &[&str], key: &str, extra: usize) -> f32 {
    let squash = |s: &str| s.replace(' ', "");
    let target = squash(key);
    let mut best = 0.0f32;
    for skip_front in 0..=extra.min(words.len().saturating_sub(1)) {
        for skip_back in 0..=(extra - skip_front).min(words.len() - skip_front - 1) {
            let span = &words[skip_front..words.len() - skip_back];
            let sim = similarity(&squash(&span.join(" ")), &target)
                - 0.05 * (skip_front + skip_back) as f32;
            best = best.max(sim);
        }
    }
    best.clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set() -> CommandSet {
        CommandSet::new()
            .command("next", &["next slide", "next"], Some("en"))
            .command("next", &["weiter", "nächste Folie"], Some("de"))
            .command("back", &["go back", "previous slide"], Some("en"))
            .command("back", &["zurück"], Some("de"))
    }

    fn heard(text: &str, lang: &str) -> Transcript {
        Transcript::new(text, Some(lang))
    }

    #[test]
    fn exact_and_punctuated_matches() {
        let m = set()
            .best_match(&heard("Next slide.", "en"), Default::default())
            .unwrap();
        assert_eq!((m.name.as_str(), m.phrase.as_str()), ("next", "next slide"));
        assert!((m.similarity - 1.0).abs() < 1e-6);
        let m = set()
            .best_match(&heard("Zurück!", "de"), Default::default())
            .unwrap();
        assert_eq!(m.name, "back");
    }

    #[test]
    fn umlaut_spellings_agree() {
        let m = set()
            .best_match(&heard("naechste folie", "de"), Default::default())
            .unwrap();
        assert_eq!(m.name, "next");
        let m = set()
            .best_match(&heard("zurueck", "de"), Default::default())
            .unwrap();
        assert_eq!(m.name, "back");
    }

    #[test]
    fn phrases_stay_in_their_language() {
        // "weiter" heard by the English model is not the German command.
        assert!(
            set()
                .best_match(&heard("weiter", "en"), Default::default())
                .is_none()
        );
        // No language on the transcript: every phrase is a candidate.
        let t = Transcript::new("weiter", None);
        assert_eq!(
            set().best_match(&t, Default::default()).unwrap().name,
            "next"
        );
    }

    #[test]
    fn ordinary_talk_is_not_a_command() {
        let opts = MatchOptions::default();
        for s in [
            "then in the next slide we will see the results",
            "i think we should go back to the beginning of the story",
            "the weather is nice today",
            "",
        ] {
            assert!(set().best_match(&heard(s, "en"), opts).is_none(), "{s}");
        }
    }

    #[test]
    fn small_slips_are_tolerated_large_ones_not() {
        let opts = MatchOptions::default();
        assert!(
            set()
                .best_match(&heard("next slides", "en"), opts)
                .is_some()
        );
        assert!(set().best_match(&heard("nex slide", "en"), opts).is_some());
        assert!(set().best_match(&heard("text slime", "en"), opts).is_none());
        assert!(set().best_match(&heard("go black", "en"), opts).is_some());
    }

    #[test]
    fn extra_words_are_opt_in() {
        let t = heard("okay next slide please", "en");
        assert!(set().best_match(&t, MatchOptions::default()).is_none());
        let opts = MatchOptions {
            extra_words: 2,
            ..Default::default()
        };
        let m = set().best_match(&t, opts).unwrap();
        assert_eq!(m.name, "next");
        assert!(m.similarity < 1.0 && m.similarity > 0.8);
    }

    #[test]
    fn confidence_follows_the_model() {
        let mut t = heard("next slide.", "en");
        t.tokens = vec![
            crate::Token {
                text: "next".into(),
                logprob: -0.1,
            },
            crate::Token {
                text: " slide".into(),
                logprob: -2.3,
            },
            crate::Token {
                text: ".".into(),
                logprob: -5.0,
            },
        ];
        let m = set().best_match(&t, Default::default()).unwrap();
        assert!(m.confidence < 0.5 && m.confidence > 0.2, "{}", m.confidence);
    }

    #[test]
    fn scored_matches_take_the_best_phrase() {
        let set = set();
        let t = heard("?", "en");
        let m = set
            .best_scored(&[(0, 0.2), (1, 0.7), (4, 0.4)], &t)
            .unwrap();
        assert_eq!((m.name.as_str(), m.phrase.as_str()), ("next", "next"));
        assert_eq!(m.source, MatchSource::Scored);
        assert!((m.confidence - 0.7).abs() < 1e-6);
        assert!(set.best_scored(&[], &t).is_none());
        assert!(set.best_scored(&[(99, 0.9)], &t).is_none());
    }

    #[test]
    fn commands_of_one_name_accumulate() {
        assert_eq!(set().commands().len(), 2);
        assert_eq!(set().commands()[0].phrases.len(), 4);
    }
}
