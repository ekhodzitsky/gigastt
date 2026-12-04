#!/usr/bin/env bash
# Build only the unchanged legacy Mel frontend and emit the synthetic input.
set -euo pipefail
umask 077

if [[ $# -ne 2 || $2 != /* ]]; then
    echo "usage: run.sh SOURCE_CHECKOUT ABSOLUTE_OUTPUT_DIR" >&2
    exit 2
fi

kit=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
source=$1
output=$2
revision=978256762fb043c933ed63f14ea3be9c22d1de57
frontend=crates/gigastt-core/src/inference/features.rs
coefficients=crates/gigastt-core/src/inference/features/gigaam_v3_frontend.bf16
test "$(git -C "$source" rev-parse HEAD)" = "$revision"
mkdir -- "$output"
build="$output/frontend"
mkdir -p -- "$build/src/features"
cp -- "$kit/Cargo.toml" "$kit/Cargo.lock" "$build/"
cp -- "$kit/src/main.rs" "$build/src/main.rs"
git -C "$source" show "$revision:$frontend" > "$build/src/features.rs"
git -C "$source" show "$revision:$coefficients" > "$build/src/features/gigaam_v3_frontend.bf16"
(
    cd -- "$build/src"
    shasum -a 256 -c - <<'SUMS'
c9209240902d0d963bd9679a1e39172c89e02206ddd225c825d84015cc85d43c  features.rs
e50a9f207afba0dbaa000b5f4cf1fcbd329bd45957ad304da065582da8d13fa0  features/gigaam_v3_frontend.bf16
SUMS
)

CARGO_INCREMENTAL=0 cargo run --release --locked --manifest-path "$build/Cargo.toml" \
    --target-dir "$output/target" -- "$output"
(
    cd -- "$output"
    shasum -a 256 -c - <<'SUMS'
34ebc1173d929b7a83b95d66c93dbd0a21bcdd591c0d9b5131a513b53396386c  warmup-mel.f32le
e5fa955a6229fd3a588454c68fa6398c3cf02d476de47d92ae5f592261e5f2da  warmup-length.i64le
SUMS
)
