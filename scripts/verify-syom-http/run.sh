#!/usr/bin/env bash
set -euo pipefail
[[ ${GITHUB_ACTIONS:-} == true && ${GITHUB_RUN_ATTEMPT:-} == 1 ]] || { echo 'First hosted attempt only' >&2; exit 1; }
P="$(git rev-parse --show-toplevel)/scripts/verify-syom-http"
OUT=${RUNNER_TEMP:?}/syom-http-qualification
BASE="$OUT/baseline-target/release/gigastt"
CANDIDATE="$OUT/candidate-target/release/gigastt"
ATTEST="$OUT/build-attestation.json"
# Resolve exactly one registry containing both source-checked dependencies.
registry=()
for candidate in "${CARGO_HOME:-$HOME/.cargo}"/registry/src/*; do
    if [[ -d "$candidate/rubato-5.1.0" && -d "$candidate/symphonia-codec-aac-0.6.1" ]]; then
        registry+=("$candidate")
    fi
done
[[ ${#registry[@]} == 1 ]] || { echo 'Ambiguous registry witnesses' >&2; exit 1; }
hash() { sha256sum "$1" | cut -d' ' -f1; }
runner=("$P/qualify.py" --mode hosted --cpus 0-3
    --baseline "$BASE" --baseline-sha256 "$(hash "$BASE")"
    --candidate "$CANDIDATE" --candidate-sha256 "$(hash "$CANDIDATE")"
    --baseline-source "$OUT/baseline" --candidate-source "$OUT/candidate"
    --registry-source "${registry[0]}"
    --model-dir "$OUT/models" --ort "$(cat "$OUT/ort-path")"
    --ffmpeg "$OUT/tools/ffmpeg" --ffprobe "$OUT/tools/ffprobe"
    --fixture-dir "$OUT/fixtures" --build-attestation "$ATTEST"
    --build-attestation-sha256 "$(hash "$ATTEST")" --out "$OUT/raw")
# No raw output/logs uploaded or printed. The finalizer exports only allowlisted
# summaries and checksums, independent of whether a scientific gate failed.
set +e
python3 "${runner[@]}" > "$OUT/runner.log" 2>&1
status=$?
set -e
python3 "$P/summarize.py" "$OUT" "$status"
exit "$status"
