#!/usr/bin/env bash
# Stage the locked tools workspace without local build outputs or model data.
set -euo pipefail
destination="${1:?expected a fresh helper source directory}"
mkdir -p "$destination/scripts" "$destination/crates/gigastt/src"
cp scripts/Cargo.toml scripts/Cargo.lock "$destination/scripts/"
# Cargo resolves every member even when only two packages are built.
for manifest in scripts/*/*/Cargo.toml; do
    member="${manifest%/*}"
    [[ "$member" != scripts/packaging/notice-tools ]] || continue
    mkdir -p "$destination/$member"
    cp "$manifest" "$destination/$member/"
    cp -R "$member/src" "$destination/$member/"
done
cp -R crates/gigastt/src/model_pack "$destination/crates/gigastt/src/"
