#!/usr/bin/env bash
# Verify independent Rust tooling without rebuilding the inference workspace.
set -euo pipefail

tool_manifests=(scripts/Cargo.toml benchmark/Cargo.toml scripts/packaging/notice-tools/Cargo.toml)

check_tool_workspace() {
    local manifest=$1
    echo "Checking $manifest"
    cargo fmt --manifest-path "$manifest" --all -- --check
    cargo test --locked --manifest-path "$manifest" --workspace
    cargo clippy --locked --manifest-path "$manifest" --workspace --all-targets -- -D warnings
}

check_tool_layout() (
    cargo run --locked --manifest-path scripts/maintenance/rust-policy/Cargo.toml
    # Exercise the exact Docker helper context before the expensive Linux image build.
    helper_src=$(mktemp -d)
    trap 'rm -rf -- "$helper_src"' EXIT
    bash scripts/runtime/stage-v4-tools.sh "$helper_src"
    cargo metadata --locked --offline --no-deps --format-version 1 \
        --manifest-path "$helper_src/scripts/Cargo.toml" >/dev/null
)

# Standalone checks keep their original ordering on hosted runners.
if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    for manifest in "${tool_manifests[@]}"; do
        check_tool_workspace "$manifest"
    done
    check_tool_layout
fi
