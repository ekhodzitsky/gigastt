#!/usr/bin/env bash
# Verify independent Rust tooling without rebuilding the inference workspace.
set -euo pipefail

for manifest in scripts/*/Cargo.toml benchmark/gates/Cargo.toml; do
    [ -f "$manifest" ] || continue
    echo "Checking $manifest"
    cargo fmt --manifest-path "$manifest" -- --check
    cargo test --locked --manifest-path "$manifest"
    cargo clippy --locked --manifest-path "$manifest" --all-targets -- -D warnings
done
cargo run --locked --manifest-path scripts/rust-policy/Cargo.toml
