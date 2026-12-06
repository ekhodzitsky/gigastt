#!/usr/bin/env bash
# One bounded same-binary diagnostic, not product qualification.
set -euo pipefail
[[ ${GITHUB_ACTIONS:-} == true && ${GITHUB_RUN_ATTEMPT:-} == 1 ]] || { echo 'First hosted attempt only' >&2; exit 1; }
ROOT=$(git rev-parse --show-toplevel)
P="$ROOT/scripts/verify-syom-http"
BASE=648122b47ffc5cb29c142c621b8619bd66174357
OUT=${RUNNER_TEMP:?}/syom-http-qualification
mkdir "$OUT" "$OUT/evidence" "$OUT/tools"
[[ $(git rev-parse refs/remotes/origin/main) == "$BASE" ]]
[[ $(df -B1 --output=avail "$OUT" | tail -1) -ge $((12 * 1024**3)) ]] || { echo 'Insufficient free disk' >&2; exit 1; }
git worktree add --detach "$OUT/baseline" "$BASE"
[[ $(git -C "$OUT/baseline" rev-parse HEAD) == "$BASE" ]]
[[ -z $(git -C "$OUT/baseline" status --porcelain --untracked-files=all) ]]
curl --disable --proto '=https' --fail --silent --show-error --connect-timeout 15 --max-time 300 \
    --max-filesize 50000000 -o "$OUT/tools/ffmpeg.tar.xz" \
    https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz
for tool in ffmpeg ffprobe; do
    tar -xJOf "$OUT/tools/ffmpeg.tar.xz" "ffmpeg-7.0.2-amd64-static/$tool" > "$OUT/tools/$tool"
done
printf '%s  %s\n' e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99 "$OUT/tools/ffmpeg" \
    4f231a1960d83e403d08f7971e271707bec278a9ae18e21b8b5b03186668450d "$OUT/tools/ffprobe" | sha256sum --check --status
chmod +x "$OUT/tools/ffmpeg" "$OUT/tools/ffprobe"
bash "$P/build_fdk.sh" "$OUT/tools"
# All exact short/long hashes are required before the single release build,
# including cross-compiler reproducibility of the FDK HE output.
python3 "$P/prepare_fixtures.py" --source "$OUT/baseline/crates/gigastt/tests/fixtures" \
    --out "$OUT/fixtures" --ffmpeg "$OUT/tools/ffmpeg" --ffprobe "$OUT/tools/ffprobe" \
    --fdk "$OUT/tools/fdk_driver" > "$OUT/fixture-admission.json"
cp "$OUT/fixture-admission.json" "$OUT/evidence/fixture-admission.json"
export RUSTUP_TOOLCHAIN=1.98.1 CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=4
(
    cd "$OUT/baseline"
    export CARGO_TARGET_DIR="$OUT/baseline-target"
    cargo build --locked --release -p gigastt --bin gigastt
    git diff --exit-code
    [[ -z $(git status --porcelain --untracked-files=all) ]]
)
# Reject a rebuilt binary differing by even one byte from the prior hosted A arm.
PYTHONPATH="$P" python3 - "$OUT" <<'PYB'
from pathlib import Path
import json
import sys
from order_control import exact_baseline_build
root = Path(sys.argv[1])
receipt, archive = exact_baseline_build(root)
(root / "evidence/build-attestation.json").write_text(json.dumps(receipt, indent=2) + "\n")
(root / "ort-path").write_text(str(archive) + "\n")
PYB
mkdir "$OUT/models"
"$OUT/baseline-target/release/gigastt" download --model-variant rnnt \
    --model-dir "$OUT/models" --skip-diarization
# Model verification is also repeated by the harness before and after each
# measured phase; the independent source checker here skips any rebuild.
PYTHONPATH="$OUT/baseline/scripts" python3 - "$OUT/models" <<'PY'
from pathlib import Path
import sys
import importlib.util
import os
spec = importlib.util.spec_from_file_location("recognition_models", Path(os.environ["PYTHONPATH"]) / "recognition-models.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
models = Path(sys.argv[1])
module.require_no_manifest(models, "rnnt")
module.verify_models(models, module.rnnt_pins())
PY
