#!/bin/bash
set -euo pipefail

unset GIT_DIR GIT_INDEX_FILE GIT_PREFIX GIT_WORK_TREE
require_clean_tree() {
    local changes
    changes=$(git status --porcelain --untracked-files=normal)
    if [[ -n "$changes" ]]; then
        echo "Commit the complete batch before running local verification." >&2
        exit 1
    fi
}

require_clean_tree
revision=${1:-$(git rev-parse HEAD)}
[[ "$(git rev-parse HEAD)" == "$revision" ]]
source scripts/check-rust-tools.sh

check_product() {
    cargo fmt --all --check
    cargo clippy --locked --workspace --all-targets -- -D warnings
    if command -v typos >/dev/null 2>&1; then
        typos
    fi
    cargo test --locked --workspace --lib --bins
}

# The four workspaces have separate build directories. Join every check even on failure.
check_product &
checks=("$!")
for manifest in "${tool_manifests[@]}"; do
    # These suites spawn Cargo and other child processes inside individual tests.
    RUST_TEST_THREADS=${RUST_TEST_THREADS:-3} check_tool_workspace "$manifest" &
    checks+=("$!")
done

failure=0
for pid in "${checks[@]}"; do
    wait "$pid" || failure=$?
done
if ((failure)); then
    exit "$failure"
fi
check_tool_layout
cargo run --quiet --locked --manifest-path scripts/maintenance/docs-tools/Cargo.toml --
require_clean_tree
[[ "$(git rev-parse HEAD)" == "$revision" ]]
