// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! Small helpers around `ort` tensors shared by the model implementations.

use ort::session::Session;
use ort::value::Tensor;

pub(crate) fn err<E: std::fmt::Display>(e: E) -> String {
    e.to_string()
}

pub(crate) fn f32t(shape: &[usize], data: Vec<f32>) -> Result<Tensor<f32>, String> {
    Tensor::from_array((shape.to_vec(), data)).map_err(err)
}

pub(crate) fn i64t(shape: &[usize], data: Vec<i64>) -> Result<Tensor<i64>, String> {
    Tensor::from_array((shape.to_vec(), data)).map_err(err)
}

/// The names of a session's inputs, for error messages and feature checks.
pub(crate) fn input_names(s: &Session) -> Vec<String> {
    s.inputs().iter().map(|i| i.name().to_string()).collect()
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
        let total: f32 = (0..3).map(|k| logprob_of(&l, k).exp()).sum();
        assert!((total - 1.0).abs() < 1e-5);
        assert!((lp - logprob_of(&l, 1)).abs() < 1e-6);
    }
}
