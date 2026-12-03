// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! Text handling for matching what was heard against what was expected.

/// Fold a text to the key used for comparison: lower case, diacritics removed
/// (`ä` and `ae` both become `a`, likewise for `o` and `u`; `ß` becomes `ss`),
/// everything that is not a letter or digit turned into one space.
pub fn normalize(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut last_space = true;
    for ch in s.chars().flat_map(char::to_lowercase) {
        let folded: &str = match ch {
            'ä' | 'à' | 'á' | 'â' | 'ã' | 'å' => "a",
            'ö' | 'ò' | 'ó' | 'ô' | 'õ' | 'ø' => "o",
            'ü' | 'ù' | 'ú' | 'û' => "u",
            'é' | 'è' | 'ê' | 'ë' => "e",
            'í' | 'ì' | 'î' | 'ï' => "i",
            'ç' => "c",
            'ñ' => "n",
            'ß' => "ss",
            _ => "",
        };
        if !folded.is_empty() {
            out.push_str(folded);
            last_space = false;
        } else if ch.is_alphanumeric() {
            out.push(ch);
            last_space = false;
        } else if !last_space {
            out.push(' ');
            last_space = true;
        }
    }
    let trimmed = out.trim_end().to_string();
    // German transcriptions write `ae`, `oe`, `ue` for umlauts; the folded
    // phrase has already lost them, so fold the digraphs too.
    trimmed
        .split(' ')
        .map(|w| w.replace("ae", "a").replace("oe", "o").replace("ue", "u"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Levenshtein distance over `char`s.
pub fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0; b.len() + 1];
    for (i, ca) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            cur[j + 1] = (prev[j] + cost).min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

/// `1 - distance / longer length`, in `[0, 1]`; two empty strings are 1.
pub fn similarity(a: &str, b: &str) -> f32 {
    let n = a.chars().count().max(b.chars().count());
    if n == 0 {
        return 1.0;
    }
    1.0 - edit_distance(a, b) as f32 / n as f32
}

/// Word errors between a reference and a hypothesis: returns
/// `(substitutions + deletions + insertions, reference words)`. Both texts go
/// through [`wer_key`] first: case and punctuation do not count, spelling
/// does.
pub fn wer(reference: &str, hypothesis: &str) -> (usize, usize) {
    let r: Vec<String> = wer_key(reference);
    let h: Vec<String> = wer_key(hypothesis);
    let mut prev: Vec<usize> = (0..=h.len()).collect();
    let mut cur = vec![0; h.len() + 1];
    for (i, rw) in r.iter().enumerate() {
        cur[0] = i + 1;
        for (j, hw) in h.iter().enumerate() {
            let cost = usize::from(rw != hw);
            cur[j + 1] = (prev[j] + cost).min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    (prev[h.len()], r.len())
}

/// Words for a word error rate: lower case, punctuation removed, `ß`/`ss`
/// and umlaut spellings kept distinct from their plain letters (`schön` and
/// `schon` are different words), hyphens split.
pub fn wer_key(s: &str) -> Vec<String> {
    let mut out = String::new();
    for ch in s.chars().flat_map(char::to_lowercase) {
        if ch.is_alphanumeric() {
            out.push(ch);
        } else if ch == '\'' || ch == '’' {
            // "don't" stays one word
        } else {
            out.push(' ');
        }
    }
    out.split_whitespace().map(str::to_string).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_case_punctuation_and_umlauts() {
        assert_eq!(normalize("Nächste Folie!"), "nachste folie");
        assert_eq!(normalize("naechste   folie."), "nachste folie");
        assert_eq!(normalize("Zurück"), "zuruck");
        assert_eq!(normalize("zurueck"), "zuruck");
        assert_eq!(normalize("Straße"), "strasse");
        assert_eq!(normalize("  Go, back! "), "go back");
        assert_eq!(normalize(""), "");
    }

    #[test]
    fn edit_distance_basics() {
        assert_eq!(edit_distance("kitten", "sitting"), 3);
        assert_eq!(edit_distance("", "abc"), 3);
        assert_eq!(edit_distance("abc", "abc"), 0);
        assert!((similarity("next slide", "next slide") - 1.0).abs() < 1e-6);
        assert!(similarity("go", "no") < 0.6);
        assert_eq!(similarity("", ""), 1.0);
    }

    #[test]
    fn word_error_rate_counts_words() {
        assert_eq!(wer("the cat sat", "the cat sat"), (0, 3));
        assert_eq!(wer("the cat sat", "the hat sat down"), (2, 3));
        assert_eq!(wer("Hello, World!", "hello world"), (0, 2));
        assert_eq!(wer("schön", "schon"), (1, 1));
        assert_eq!(wer("don't go", "dont go").0, 0);
    }
}
