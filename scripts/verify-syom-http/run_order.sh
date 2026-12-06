#!/usr/bin/env bash
set -euo pipefail
[[ ${GITHUB_ACTIONS:-} == true && ${GITHUB_RUN_ATTEMPT:-} == 1 ]] || { echo 'First hosted attempt only' >&2; exit 1; }
P="$(git rev-parse --show-toplevel)/scripts/verify-syom-http"
OUT=${RUNNER_TEMP:?}/syom-http-qualification
registry=()
for candidate in "${CARGO_HOME:-$HOME/.cargo}"/registry/src/*; do
    if [[ -d "$candidate/rubato-5.1.0" && -d "$candidate/symphonia-codec-aac-0.6.1" ]]; then
        registry+=("$candidate")
    fi
done
[[ ${#registry[@]} == 1 ]] || { echo 'Ambiguous registry witnesses' >&2; exit 1; }
set +e
python3 "$P/order_control.py" "$OUT" "${registry[0]}" > "$OUT/order-control.log" 2>&1
status=$?
set -e
# Do not echo private runner logs, paths, transcripts, or raw responses.
exit "$status"
