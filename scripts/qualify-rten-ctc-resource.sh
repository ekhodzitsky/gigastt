#!/usr/bin/env bash
# Diagnostic-only job. A failure is terminal; no retry or ordinary CI change.
set -euo pipefail
source_root="$(pwd -P)"
work="$(mktemp -d "${RUNNER_TEMP:-/tmp}/gigastt-rten-ctc.XXXXXX")"
suffix="$(basename "$work" | tr '[:upper:]' '[:lower:]')"
image="gigastt-rten-ctc:$suffix"
helper="gigastt-rten-helper:$suffix"
supervisor="gigastt-rten-supervisor:$suffix"
extractor="gigastt-rten-extractor:$suffix"
container="$suffix"
cleanup() {
    docker rm -f "$container" >/dev/null 2>&1 || true
    docker image rm "$extractor" "$image" "$helper" "$supervisor" >/dev/null 2>&1 || true
    rm -rf -- "$work"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

source scripts/check-v4-container-ctc.sh
check_disk $((16 * 1024 ** 3))
check_memory
printf 'Source: '; git rev-parse HEAD
printf 'Tree: '; git rev-parse HEAD^{tree}
sha256sum Cargo.lock scripts/qualify-rten-ctc-resource.py scripts/check-rten-ctc-extraction.py

# The runner may use CPython 3.14. Resolve only the exact CP313 wheel;
# the downloaded wheel is installed and used in a separate extraction image.
python3 -m venv "$work/download-venv"
wheel_name=pyarrow-20.0.0-cp313-cp313-manylinux_2_28_x86_64.whl
printf '%s\n' 'pyarrow==20.0.0 --hash=sha256:97c8dc984ed09cb07d618d57d8d4b67a5100a30c3818c2fb0b04599f0da2de7b' > "$work/requirements.txt"
timeout 120 "$work/download-venv/bin/python" -m pip download --no-deps --only-binary=:all: \
    --platform manylinux_2_28_x86_64 --implementation cp --python-version 313 --abi cp313 \
    --require-hashes --retries 0 --timeout 30 -d "$work/wheels" -r "$work/requirements.txt"
python3 scripts/check-rten-ctc-extraction.py wheel "$work/wheels/$wheel_name"

docker buildx build --progress plain --platform linux/amd64 --target v4-cpu --load \
    --build-context 'rust:1.94-trixie=docker-image://rust@sha256:b644cc33aee7a2b32ff3e1198711f8ad3a69ae29a58e1a674e97f75776b88186' \
    --build-context 'debian:trixie-slim=docker-image://debian@sha256:ab3b3c8c5159eebfca4376430132d53c4d425f869c765ecbe47177a030da575d' \
    -t "$image" .

docker buildx build --progress plain --platform linux/amd64 --load -t "$helper" - <<'DOCKERFILE'
FROM ubuntu@sha256:0d5255be560e2d2ddcfbfda88549e9e815ef29e7cd7fc62183d5709e6e2963c6
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc-15=15.2.0-16ubuntu1 binutils=2.46-3ubuntu2.1 libc6-dev=2.43-2ubuntu2.7 \
    python3 minisign=0.12-1build1 && rm -rf /var/lib/apt/lists/*
DOCKERFILE
docker build --pull=false --build-arg "APP_IMAGE=$image" -t "$supervisor" - <<'DOCKERFILE'
ARG APP_IMAGE
FROM ${APP_IMAGE}
USER root
RUN apt-get update && apt-get install -y --no-install-recommends python3 && rm -rf /var/lib/apt/lists/*
USER gigastt
DOCKERFILE
# Keep the measured supervisor unchanged. Only the extractor has venv/pip.
docker build --pull=false --build-arg "APP_IMAGE=$supervisor" -t "$extractor" - <<'DOCKERFILE'
ARG APP_IMAGE
FROM ${APP_IMAGE}
USER root
RUN apt-get update && apt-get install -y --no-install-recommends python3-venv && rm -rf /var/lib/apt/lists/*
USER gigastt
DOCKERFILE
for tag in "$image" "$helper" "$supervisor" "$extractor"; do
    docker image inspect --format '{{.Id}} {{.Os}}/{{.Architecture}}' "$tag"
done
docker run --rm --network none --entrypoint sha256sum "$image" /usr/local/bin/gigastt
docker run --rm --network none --entrypoint sha256sum "$supervisor" /usr/local/bin/gigastt
docker run --rm --network none --entrypoint python3 "$supervisor" --version
extraction_mounts=(--user "$(id -u):$(id -g)" --mount "type=bind,source=$source_root,target=/src,readonly" --mount "type=bind,source=$work,target=/inputs")
docker run --rm --network none "${extraction_mounts[@]}" --entrypoint sh "$extractor" -ec '
    python3 /src/scripts/check-rten-ctc-extraction.py python
    python3 -m venv /inputs/extract-venv
    /inputs/extract-venv/bin/python /src/scripts/check-rten-ctc-extraction.py python
    /inputs/extract-venv/bin/python /src/scripts/check-rten-ctc-extraction.py wheel /inputs/wheels/pyarrow-20.0.0-cp313-cp313-manylinux_2_28_x86_64.whl
    /inputs/extract-venv/bin/python -m pip install --no-index --no-deps --require-hashes --find-links /inputs/wheels -r /inputs/requirements.txt
    /inputs/extract-venv/bin/python -c "import pyarrow.parquet, pyarrow; assert pyarrow.__version__ == \"20.0.0\"; print(pyarrow.__version__)"
'
check_disk $((16 * 1024 ** 3))
check_memory

mounts=(--user "$(id -u):$(id -g)" --mount "type=bind,source=$source_root,target=/src,readonly" --mount "type=bind,source=$work,target=/inputs")
fetch V4-MODEL-CATALOGUE.json 3697 b29f58e369f60b0aca630a0b03ddd78110117847e83973a71c3b42e4ac216915
fetch V4-MODEL-CATALOGUE.json.minisig 306 a6c03a4e98e7c027b405ee45e64d4df2cea5fbb8f4182f60b1ddbfece315d4f4
fetch V4-MODEL-SHA256SUMS.txt 1599 6405fa5cc5480b7ed70a6f3726b4dc217f0b4047f3e6c49c5f62052a5be5614f
fetch V4-MODEL-SHA256SUMS.txt.minisig 306 a433cbdae8c847bc05a0be5198267266d2f4a0496e78bac1013bbc292b3d5bc3
printf '%s  %s\n' '254da0c736e3f94d8ed7beec15366f10201157a368cc82aaca7806fea49c7961' models/gigastt-release-minisign.pub | sha256sum -c -
verify_signature V4-MODEL-CATALOGUE.json
cmp models/v4-release-manifest.json "$work/V4-MODEL-CATALOGUE.json"
verify_signature V4-MODEL-SHA256SUMS.txt
require_space 195270338
curl --fail --location --silent --show-error --max-time 300 --max-filesize 195270338 \
    "https://files.pythonhosted.org/packages/59/00/2c05c7f5b6c01e823ac807390554db656bda5f6d34a21f2d4ae82751135d/$wheel" -o "$work/$wheel"
printf '%s  %s\n' '8b4b731a5652258d84e10dd9c28d68d391e5a81a97a482348f602649837611da' "$work/$wheel" | sha256sum -c -
docker run --rm --network none "${mounts[@]}" "$helper" python3 /src/scripts/build-v4-mkl-runtime.py "/inputs/$wheel" /inputs/runtime --cc gcc-15
chmod -R a+rX "$work/runtime"
find "$work/runtime" -type f -print0 | sort -z | xargs -0 sha256sum
check_disk 0
ctc=gigaam-v4-ctc-fp32-cpu-v1
fetch_bundle "$ctc"
install_bundle "$ctc" ctc

# Archived source revision and exact complete Parquet files. Only six admitted
# audio records are extracted; the others are never materialized or published.
revision=168de341b3db6859a9bac1c50a2ef5e3b47647e0
fetch_parquet() {
    local config="$1" bytes="$2" sha="$3"
    require_space "$bytes"
    curl --fail --location --silent --show-error --max-time 600 --max-filesize "$bytes" \
        "https://huggingface.co/datasets/google/fleurs/resolve/$revision/$config/test/0000.parquet" -o "$work/$config.parquet"
    test "$(stat -c %s "$work/$config.parquet")" -eq "$bytes"
    printf '%s  %s\n' "$sha" "$work/$config.parquet" | sha256sum -c -
    check_disk 0
}
fetch_parquet ru_ru 564710562 1e5bbee150c05a219c6c318e95d765886d34b4d179e8ab06dbecdb2791ac9a5d
fetch_parquet en_us 401722686 6428a4d04d3aac29e16b45e039bb1470a8bd7aa334cf92f7984c9c520d1f234d
docker run --rm --network none "${extraction_mounts[@]}" --entrypoint /inputs/extract-venv/bin/python "$extractor" \
    /src/scripts/qualify-rten-ctc-resource.py extract /inputs
chmod a+rx "$work"
chmod a+r "$work"/*.wav
check_disk 0
check_memory

# Select distinct exposed physical cores deterministically; no claim of
# physical-host exclusivity. Both arms use the same app core, controller separate.
cpus="$(python3 - <<'PY'
import os
from pathlib import Path
allowed = sorted(os.sched_getaffinity(0))
cores = {}
for cpu in allowed:
    root = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
    identity = (root.joinpath("physical_package_id").read_text().strip(),
                root.joinpath("core_id").read_text().strip())
    cores.setdefault(identity, cpu)
if len(cores) < 2:
    raise SystemExit("two distinct exposed cores required")
print(",".join(map(str, sorted(cores.values())[:2])))
PY
)"
lscpu
test "$(docker run --rm --network none --entrypoint sha256sum "$image" /usr/local/bin/gigastt)" = "$(docker run --rm --network none --entrypoint sha256sum "$supervisor" /usr/local/bin/gigastt)"
timeout --kill-after=30 1260 docker run --rm --name "$container" --network none --no-healthcheck \
    --cpuset-cpus "$cpus" --memory 6g --memory-swap 6g \
    --mount "type=bind,source=$source_root/scripts/qualify-rten-ctc-resource.py,target=/trial.py,readonly" \
    --mount "type=bind,source=$work,target=/inputs,readonly" \
    --entrypoint python3 "$supervisor" /trial.py run /inputs
