#!/usr/bin/env bash
set -euo pipefail
exec 2>&1
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
export CARGO_TERM_COLOR="${CARGO_TERM_COLOR:-always}"
# Tests that need the model files (about 76 MiB for English and German, put in
# this directory by `cstt-eval fetch`) skip when they are absent.
export CSTT_CACHE="${CSTT_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/cstt}"

# Retain the exact committed graph used by all locked checks.
cp Cargo.lock "${ARTIFACT_ROOT:?}/Cargo.lock"

rustc --version
cargo fmt --all --check
cargo metadata --locked --format-version 1 > dependency-metadata.json
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace
