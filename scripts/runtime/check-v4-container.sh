#!/usr/bin/env bash
# Explicit, bounded CI-only qualification of the Linux amd64 CPU target.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source_root="$PWD"
[[ $# -eq 0 || ( $# -eq 1 && "$1" == --ctc-only ) ]] || exit 2
qualification_mode="${1:-}"
application_version="$(cargo metadata --locked --no-deps --format-version 1 | jq -er '.packages[] | select(.name == "gigastt") | .version')"
work="$(mktemp -d "${RUNNER_TEMP:-/tmp}/gigastt-v4-container.XXXXXX")"
# These containers and images belong solely to this invocation.
suffix="$(basename "$work" | tr '[:upper:]' '[:lower:]')"
image="gigastt-v4-cpu-check:$suffix"
helper="gigastt-v4-check-helper:$suffix"
server="$suffix-server"
negative="$suffix-negative"
cleanup() {
    docker logs "$server" 2>/dev/null || true
    if [[ "$qualification_mode" == --ctc-only ]]; then
        docker inspect --format '{{json .State}}' "$server" 2>/dev/null || true
        docker exec "$server" cat /sys/fs/cgroup/memory.peak /sys/fs/cgroup/memory.events 2>/dev/null || true
    fi
    docker rm -f "$server" "$negative" >/dev/null 2>&1 || true
    docker image rm "$image" "$helper" >/dev/null 2>&1 || true
    rm -rf -- "$work"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# The published model archive and helper wheel are fetched outside the runtime image.
# The application build pins the original tags to specific amd64 base manifests.
docker version
printf 'Source commit: '; git rev-parse HEAD
printf 'Initial disk: '; df -h "$work"
docker buildx build -f packaging/docker/Dockerfile --progress plain --platform linux/amd64 --target v4-cpu --load \
    --build-context 'rust:1.94-trixie=docker-image://rust@sha256:b644cc33aee7a2b32ff3e1198711f8ad3a69ae29a58e1a674e97f75776b88186' \
    --build-context 'debian:trixie-slim=docker-image://debian@sha256:ab3b3c8c5159eebfca4376430132d53c4d425f869c765ecbe47177a030da575d' \
    -t "$image" .
docker image inspect --format '{{.Id}} {{.Os}}/{{.Architecture}} {{.Config.User}} {{.Config.Entrypoint}}' "$image"
test "$(docker image inspect --format '{{.Os}}/{{.Architecture}} {{.Config.User}}' "$image")" = 'linux/amd64 gigastt'
test "$(docker run --rm --network none "$image" --version)" = "gigastt $application_version"
docker run --rm --network none --entrypoint sha256sum "$image" /usr/local/bin/gigastt
# Check complete notice bytes in the built image, not just the source COPY lines.
for path in packaging/notices/opura-0.2.14/LICENSE packaging/notices/opura-0.2.14/THIRD_PARTY_NOTICES.md \
    packaging/notices/syom-0.10.3/LICENSE packaging/notices/syom-0.10.3/NOTICE \
    packaging/notices/unlace-0.2.5/LICENSE; do
    docker run --rm --network none --entrypoint cat "$image" "/usr/local/share/doc/gigastt/${path#packaging/}" > "$work/notice"
    cmp "$path" "$work/notice"
done
docker run --rm --network none --entrypoint cat "$image" /usr/local/share/doc/gigastt/LICENSE-GigaAM-frontend > "$work/notice"
cmp crates/gigastt-core/src/inference/v4/frontend/gigaam_v4_frontend.LICENSE "$work/notice"

# The bridge profile pins compiler output bytes. Ubuntu Resolute is used only by
# this temporary validation helper; the product image contains neither MKL nor Python.
helper_src="$work/helper-source"
for tool in model-pack-tools container-tools; do
    mkdir -p "$helper_src/scripts/$tool"
    cp "scripts/$tool/Cargo.toml" "scripts/$tool/Cargo.lock" "$helper_src/scripts/$tool/"
    cp -R "scripts/$tool/src" "$helper_src/scripts/$tool/"
done
mkdir -p "$helper_src/crates/gigastt/src"
cp -R crates/gigastt/src/model_pack "$helper_src/crates/gigastt/src/"
docker buildx build --progress plain --platform linux/amd64 --load -t "$helper" \
    -f "$source_root/packaging/docker/Dockerfile.v4-tools" "$helper_src"
rm -rf "$helper_src"
docker image inspect --format '{{.Id}} {{.Os}}/{{.Architecture}}' "$helper"
docker run --rm --network none "$helper" sh -c 'gcc-15 --version; ld --version; ldd --version; dpkg-query -W gcc-15 binutils libc6-dev minisign zlib1g'
if [[ "$qualification_mode" == --ctc-only ]]; then
    source scripts/runtime/check-v4-container-ctc.sh
    run_ctc
    exit
fi

# Model provisioning needs under 6 GiB (archive + extracted pack + MKL wheel/runtime).
# Refuse to start the download if the selected runner cannot hold the verified inputs.
free="$(df -B1 --output=avail "$work" | tail -1)"
test "$free" -ge 6442450944
release='https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0'
archive='gigastt-gigaam-v4-rnnt-fp32-cpu-v1.tar.gz'
wheel='mkl-2024.2.0-py2.py3-none-manylinux1_x86_64.whl'
model_hash='7894659c91616154b253eb066309c9e2a34a6d24f4efdf682b40d748c414c2d3'
curl --fail --location --silent --show-error --max-time 600 --max-filesize 1219839612 "$release/$archive" -o "$work/$archive"
curl --fail --location --silent --show-error --max-time 60 --max-filesize 342 "$release/$archive.minisig" -o "$work/$archive.minisig"
curl --fail --location --silent --show-error --max-time 60 --max-filesize 1599 "$release/V4-MODEL-SHA256SUMS.txt" -o "$work/V4-MODEL-SHA256SUMS.txt"
curl --fail --location --silent --show-error --max-time 60 --max-filesize 306 "$release/V4-MODEL-SHA256SUMS.txt.minisig" -o "$work/V4-MODEL-SHA256SUMS.txt.minisig"
curl --fail --location --silent --show-error --max-time 300 --max-filesize 195270338 \
    "https://files.pythonhosted.org/packages/59/00/2c05c7f5b6c01e823ac807390554db656bda5f6d34a21f2d4ae82751135d/$wheel" -o "$work/$wheel"
(
    cd "$work"
    printf '%s  %s\n' "$model_hash" "$archive" | sha256sum -c -
    printf '%s  %s\n' '8b4b731a5652258d84e10dd9c28d68d391e5a81a97a482348f602649837611da' "$wheel" | sha256sum -c -
    printf '%s  %s\n' '6405fa5cc5480b7ed70a6f3726b4dc217f0b4047f3e6c49c5f62052a5be5614f' V4-MODEL-SHA256SUMS.txt | sha256sum -c -
    grep -Fx "$model_hash  $archive" V4-MODEL-SHA256SUMS.txt
)
printf '%s  %s\n' '254da0c736e3f94d8ed7beec15366f10201157a368cc82aaca7806fea49c7961' models/gigastt-release-minisign.pub | sha256sum -c -
# Verify the production signatures and exact per-member catalogue offline. The helper
# verifies the wheel, every vendor file and the previously qualified shim hash.
mounts=(--user "$(id -u):$(id -g)" --mount "type=bind,source=$source_root,target=/src,readonly" --mount "type=bind,source=$work,target=/inputs")
docker run --rm --network none "${mounts[@]}" "$helper" minisign -Vm /inputs/V4-MODEL-SHA256SUMS.txt -p /src/models/gigastt-release-minisign.pub
docker run --rm --network none "${mounts[@]}" "$helper" minisign -Vm "/inputs/$archive" -p /src/models/gigastt-release-minisign.pub
docker run --rm --network none "${mounts[@]}" "$helper" package-v4-rnnt --offline install --archive "/inputs/$archive" --sha256 "$model_hash" --destination /inputs/pack
docker run --rm --network none "${mounts[@]}" "$helper" build-v4-mkl-runtime "/inputs/$wheel" /inputs/runtime --cc gcc-15 --source-dir /src/crates/gigastt-core/src/inference/v4/frontend
# Inputs are owned by the runner UID; the unprivileged server UID reads them via
# readonly mounts. Permission adjustments affect only the newly verified scratch tree.
chmod -R a+rX "$work/pack" "$work/runtime"
find "$work/pack" "$work/runtime" -type f -print0 | sort -z | xargs -0 sha256sum
printf 'Provisioned inputs bytes: '; du -sb "$work"
test "$(du -sb "$work" | cut -f1)" -le 6442450944
printf 'Disk after provisioning: '; df -h "$work"

model_mount=(--mount "type=bind,source=$work/pack,target=/models/v4,readonly")
runtime_mount=(--mount "type=bind,source=$work/runtime,target=/runtime/mkl,readonly")
profile=(--model-family gigaam_v4 --model-head rnnt --model-precision fp32 --transcript-style raw --encoder-intra-threads 1 --pool-size 1 --pool-min-size 1 --execution-provider cpu)
serve=(serve --host 127.0.0.1 --port 9876)
file_pack=(--model-dir /models/v4/file)
mkl=(--v4-mkl-runtime-dir /runtime/mkl)
native=(--v4-streaming-model-dir /models/v4/native --v4-streaming-future-context-ms 320)

reject() {
    local label="$1" expected="$2" rc=0
    shift 2
    timeout 45s docker run --rm --network none --name "$negative" "$@" > "$work/rejection.log" 2>&1 || rc=$?
    cat "$work/rejection.log"
    test "$rc" -eq "$expected" # Docker/timeout failures do not count as application rejection.
    printf '%s: explicit application exit %s\n' "$label" "$expected"
}
# No model calls in negative startup cases. The stock selector must still be legacy.
reject legacy-default 1 "$image" download --model-dir /home/gigastt/.gigastt/models --skip-diarization
grep -F 'offline mode' "$work/rejection.log"
grep -F 'v3_rnnt_encoder_int8.onnx' "$work/rejection.log"
reject missing-pack 1 "${runtime_mount[@]}" "$image" "${serve[@]}" "${profile[@]}" "${file_pack[@]}" "${mkl[@]}"
grep -F 'model load error' "$work/rejection.log"
reject wrong-pack 1 "${model_mount[@]}" "${runtime_mount[@]}" "$image" "${serve[@]}" "${profile[@]}" --model-dir /models/v4/native "${mkl[@]}"
grep -F 'model load error' "$work/rejection.log"
reject missing-runtime 1 "${model_mount[@]}" "$image" "${serve[@]}" "${profile[@]}" "${file_pack[@]}" "${mkl[@]}"
grep -Ei 'runtime|MKL' "$work/rejection.log"
cp -a "$work/runtime" "$work/wrong-runtime"
printf 'invalid bridge bytes\n' > "$work/wrong-runtime/libgigastt_v4_mkl.so"
reject wrong-runtime 1 "${model_mount[@]}" --mount "type=bind,source=$work/wrong-runtime,target=/runtime/mkl,readonly" "$image" "${serve[@]}" "${profile[@]}" "${file_pack[@]}" "${mkl[@]}"
grep -F 'invalid MKL artifact size or type: libgigastt_v4_mkl.so' "$work/rejection.log"
test "$(du -sb "$work" | cut -f1)" -le 6442450944
reject int8 2 "$image" "${serve[@]}" --model-family gigaam_v4 --model-head rnnt --model-precision int8 --transcript-style raw "${file_pack[@]}" "${mkl[@]}"
grep -F 'fp32' "$work/rejection.log"

# Both successful requests run on loopback inside an isolated network namespace.
# The helper shares only this namespace; no ports, host networking or extra capabilities.
docker run -d --network none --name "$server" "${model_mount[@]}" "${runtime_mount[@]}" "$image" "${serve[@]}" "${profile[@]}" "${file_pack[@]}" "${mkl[@]}" "${native[@]}"
test "$(docker inspect --format '{{.HostConfig.NetworkMode}}' "$server")" = none
test "$(docker inspect --format '{{range .Mounts}}{{.Destination}}={{.RW}} {{end}}' "$server" | tr ' ' '\n' | sort | grep -v '^$')" = $'/models/v4=false\n/runtime/mkl=false'
docker run --rm --network "container:$server" --mount "type=bind,source=$source_root,target=/src,readonly" "$helper" \
    check-v4-container-consumer http://127.0.0.1:9876 /src/crates/gigastt/tests/fixtures/golos_00.wav
docker stats --no-stream "$server"
docker stop --time 15 "$server"
# Successful shutdown is separate from the application's terminal WS Stop.
test "$(docker inspect --format '{{.State.ExitCode}}' "$server")" -eq 0
