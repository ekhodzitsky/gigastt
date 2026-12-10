#!/usr/bin/env bash
# Verify independent Rust tooling without rebuilding the inference workspace.
set -euo pipefail

for manifest in scripts/Cargo.toml benchmark/Cargo.toml scripts/packaging/notice-tools/Cargo.toml; do
    echo "Checking $manifest"
    cargo fmt --manifest-path "$manifest" --all -- --check
    cargo test --locked --manifest-path "$manifest" --workspace
    cargo clippy --locked --manifest-path "$manifest" --workspace --all-targets -- -D warnings
done
cargo run --locked --manifest-path scripts/maintenance/rust-policy/Cargo.toml
