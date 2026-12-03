// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! Print the inputs and outputs of ONNX or ORT model files:
//! `cargo run -p cstt-local --example inspect -- models/.../encoder.ort ...`

use chws::{Accelerator, Backend, OpenOptions};

fn main() {
    let onnx = cnnx::Cnnx::new();
    for p in std::env::args().skip(1) {
        match onnx.open(
            std::path::Path::new(&p),
            Accelerator::Cpu,
            &OpenOptions::default(),
        ) {
            Ok(s) => {
                println!("== {p}");
                for i in s.inputs() {
                    println!("  in  {} {:?} {:?}", i.name, i.dtype, i.shape);
                }
                for o in s.outputs() {
                    println!("  out {} {:?} {:?}", o.name, o.dtype, o.shape);
                }
            }
            Err(e) => println!("== {p}: ERROR {e}"),
        }
    }
}
