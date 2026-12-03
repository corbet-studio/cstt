// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! Small helpers around `chws::Tensor` shared by the model drivers.

use chws::Tensor;

pub(crate) fn err<E: std::fmt::Display>(e: E) -> String {
    e.to_string()
}

pub(crate) fn f32t(shape: &[usize], data: Vec<f32>) -> Result<Tensor, String> {
    Tensor::f32(shape.to_vec(), data).map_err(err)
}

pub(crate) fn i64t(shape: &[usize], data: Vec<i64>) -> Result<Tensor, String> {
    Tensor::i64(shape.to_vec(), data).map_err(err)
}

/// The output called `name`.
pub(crate) fn get<'a>(out: &'a [(String, Tensor)], name: &str) -> Result<&'a Tensor, String> {
    out.iter()
        .find(|(n, _)| n == name)
        .map(|(_, t)| t)
        .ok_or_else(|| format!("the model returned no output {name:?}"))
}

/// The output called `name`, as `f32` values.
pub(crate) fn get_f32<'a>(out: &'a [(String, Tensor)], name: &str) -> Result<&'a [f32], String> {
    get(out, name)?
        .as_f32()
        .ok_or_else(|| format!("output {name:?} is not f32"))
}

/// The output called `name`, as `i64` values.
pub(crate) fn get_i64<'a>(out: &'a [(String, Tensor)], name: &str) -> Result<&'a [i64], String> {
    get(out, name)?
        .as_i64()
        .ok_or_else(|| format!("output {name:?} is not i64"))
}

/// Remove and return the output called `name`.
pub(crate) fn take(out: &mut Vec<(String, Tensor)>, name: &str) -> Result<Tensor, String> {
    let i = out
        .iter()
        .position(|(n, _)| n == name)
        .ok_or_else(|| format!("the model returned no output {name:?}"))?;
    Ok(out.swap_remove(i).1)
}

/// Log probability of the largest logit: `max - log sum exp`, and its index.
pub(crate) fn argmax_logprob(logits: &[f32]) -> (usize, f32) {
    let mut best = 0usize;
    let mut m = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > m {
            m = v;
            best = i;
        }
    }
    let sum: f32 = logits.iter().map(|&v| (v - m).exp()).sum();
    (best, -(sum.ln()))
}

/// Log probability of one token under the softmax of `logits`.
pub(crate) fn logprob_of(logits: &[f32], token: usize) -> f32 {
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = logits.iter().map(|&v| (v - m).exp()).sum();
    logits[token] - m - sum.ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logprobs_are_a_softmax() {
        let l = [1.0f32, 3.0, 2.0];
        let (i, lp) = argmax_logprob(&l);
        assert_eq!(i, 1);
        let softmax_max = 3f32.exp() / (1f32.exp() + 3f32.exp() + 2f32.exp());
        assert!((lp - softmax_max.ln()).abs() < 1e-5);
    }

    #[test]
    fn outputs_are_found_by_name_and_type() {
        let mut out = vec![
            ("a".to_string(), f32t(&[2], vec![1.0, 2.0]).unwrap()),
            ("b".to_string(), i64t(&[1], vec![7]).unwrap()),
        ];
        assert_eq!(get_f32(&out, "a").unwrap(), &[1.0, 2.0]);
        assert_eq!(get_i64(&out, "b").unwrap(), &[7]);
        assert!(get_f32(&out, "b").is_err());
        assert!(get(&out, "c").is_err());
        assert_eq!(take(&mut out, "a").unwrap().shape, vec![2]);
        assert!(take(&mut out, "a").is_err());
    }
}
