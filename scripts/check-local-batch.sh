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
cargo fmt --all --check
bash scripts/check-rust-tools.sh
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo clippy-production
if command -v typos >/dev/null 2>&1; then
    typos
fi
cargo test --locked --workspace --lib --bins
cargo run --quiet --locked --manifest-path scripts/maintenance/docs-tools/Cargo.toml --
require_clean_tree
[[ "$(git rev-parse HEAD)" == "$revision" ]]
