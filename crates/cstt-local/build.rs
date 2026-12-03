// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! The WebGPU build of ONNX Runtime links Dawn as a shared library that `ort`
//! places beside the binaries; let this binary find it next to itself.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let origin = match std::env::var("CARGO_CFG_TARGET_OS")
        .unwrap_or_default()
        .as_str()
    {
        "linux" => "$ORIGIN",
        "macos" => "@loader_path",
        _ => return,
    };
    for dir in [origin.to_string(), format!("{origin}/..")] {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
    }
}
