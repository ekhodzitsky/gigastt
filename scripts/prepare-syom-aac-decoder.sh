#!/usr/bin/env bash
# This diagnostic build does not change either immutable source tree's tracked files.
set -euo pipefail
[[ ${GITHUB_ACTIONS:-} == true && ${GITHUB_RUN_ATTEMPT:-} == 1 ]] || { echo 'Hosted diagnostic only' >&2; exit 1; }
ROOT=$(git rev-parse --show-toplevel)
BASE=648122b47ffc5cb29c142c621b8619bd66174357
CANDIDATE=697038547d8f6bdf567fbf2a91a7565eb549a46b
ARCHIVE=08a6deaa713c265c323ececfdf31eee76ad0c173
OUT=${RUNNER_TEMP:?}/syom-aac-qualification
mkdir "$OUT"
mkdir "$OUT/evidence" "$OUT/tools"
# Ref movement requires a new explicit comparison; do not infer an effective baseline.
[[ $(git rev-parse refs/remotes/origin/main) == "$BASE" ]]
[[ $(git rev-parse refs/remotes/origin/feat/optional-syom-aac-current) == "$CANDIDATE" ]]
git merge-base --is-ancestor "$BASE" "$CANDIDATE"
# Check space before any two independent release builds.
[[ $(df -B1 --output=avail "$OUT" | tail -1) -ge $((12 * 1024**3)) ]] || { echo 'Insufficient free disk' >&2; exit 1; }
for spec in "baseline:$BASE" "candidate:$CANDIDATE"; do
    label=${spec%%:*}
    sha=${spec#*:}
    git worktree add --detach "$OUT/$label" "$sha"
    [[ $(git -C "$OUT/$label" rev-parse HEAD) == "$sha" ]]
    [[ -z $(git -C "$OUT/$label" status --porcelain) ]]
done
# Historical diagnostic program is reused without changing its measured code.
git show "$ARCHIVE:scripts/compare-aac-decoders.py" > "$OUT/tools/compare-aac-decoders.py"
git show "$ARCHIVE:crates/gigastt-core/examples/aac_probe.rs" > "$OUT/tools/aac_probe.rs"
printf '%s  %s\n' effe2ab6eae604ee36dc2b9da083feea86dece0ec03a15b5ed9d00cd9a72a0cb "$OUT/tools/compare-aac-decoders.py" \
    1d6aafc24a32ce50e5e752b617dc50781c6739c616ae07e0a5b50f2050f09ba1 "$OUT/tools/aac_probe.rs" | sha256sum --check --status
# Extract one known archive member without creating any tar-selected paths. Never
# execute an unverified download. The retained historical executable hash decides
# admission, not the mutable release URL or a version string alone.
curl --disable --proto '=https' --fail --silent --show-error --connect-timeout 15 --max-time 300 \
    --max-filesize 50000000 -o "$OUT/tools/ffmpeg.tar.xz" \
    https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz
tar -xJOf "$OUT/tools/ffmpeg.tar.xz" ffmpeg-7.0.2-amd64-static/ffmpeg > "$OUT/tools/ffmpeg"
printf '%s  %s\n' e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99 "$OUT/tools/ffmpeg" | sha256sum --check --status
chmod +x "$OUT/tools/ffmpeg"
export PATH="$OUT/tools:$PATH"
python3 "$ROOT/scripts/qualify-syom-aac-decoder.py" --prepare-fixtures
export RUSTUP_TOOLCHAIN=1.98.1 CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=4
# Release builds are sequential with disjoint targets; registry and static ORT
# cache may be shared only because their exact resolved content is verified.
for label in baseline candidate; do
    src="$OUT/$label"
    dst="$src/crates/gigastt-core/examples/aac_probe.rs"
    [[ ! -e "$dst" ]]
    cp "$OUT/tools/aac_probe.rs" "$dst"
    flags=()
    if [[ $label == candidate ]]; then flags=(--features extended-aac); fi
    (
        cd "$src"
        export CARGO_TARGET_DIR="$OUT/$label-target"
        cargo build --locked --release -p gigastt-core --example aac_probe "${flags[@]}"
        # The diagnostic overlay is the only non-tracked source input.
        git diff --exit-code
        [[ $(git status --porcelain --untracked-files=all) == '?? crates/gigastt-core/examples/aac_probe.rs' ]]
    )
    python3 "$ROOT/scripts/qualify-syom-aac-decoder.py" --attest "$label"
done
