# Sourced only by the explicit supplemental qualification mode after image builds.
release='https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0'
wheel='mkl-2024.2.0-py2.py3-none-manylinux1_x86_64.whl'
scratch_limit=$((14 * 1024 ** 3))
check_disk() {
    test "$(df -B1 --output=avail "$work" | tail -1)" -ge "$1"
    test "$(du -sb "$work" | cut -f1)" -le "$scratch_limit"
}
require_space() {
    local additional="$1" allocated free
    allocated=$(du -sb "$work" | cut -f1)
    free=$(df -B1 --output=avail "$work" | tail -1)
    # Conservative metadata margin for multi-file packs. Check *before* any
    # write as well as after; the signed installer enforces exact member sizes.
    local needed=$((additional + 1024 * 1024))
    test "$free" -ge "$needed" || return 1
    test "$((allocated + needed))" -le "$scratch_limit"
}
check_memory() {
    local total available
    total=$(awk '$1=="MemTotal:" {print $2}' /proc/meminfo)
    available=$(awk '$1=="MemAvailable:" {print $2}' /proc/meminfo)
    require_memory "$total" "$available" "$1"
}
require_memory() {
    local total="$1" available="$2" required="$3"
    [[ "$total" =~ ^[0-9]+$ && "$available" =~ ^[0-9]+$ ]] || return 1
    printf 'MemTotal KiB=%s MemAvailable KiB=%s required available GiB=%s\n' "$total" "$available" "$required"
    test "$total" -ge $((15 * 1024 ** 2)) || return 1
    test "$available" -le "$total" || return 1
    test "$available" -ge $(("$required" * 1024 ** 2))
}
fetch() {
    local name="$1" bytes="$2" digest="$3"
    require_space "$bytes"
    curl --fail --location --silent --show-error --max-time 600 --max-filesize "$bytes" "$release/$name" -o "$work/$name"
    test "$(stat -c %s "$work/$name")" -eq "$bytes"
    printf '%s  %s\n' "$digest" "$work/$name" | sha256sum -c -
    check_disk 0
}
verify_signature() {
    docker run --rm --network none "${mounts[@]}" "$helper" minisign -Vm "/inputs/$1" -p /src/models/gigastt-release-minisign.pub
}
# Catalogue bytes are themselves pinned and signature-verified. Match every
# selected index/volume digest against the independent signed checksum list.
fetch_bundle() {
    local bundle="$1" name bytes digest
    local rows
    rows=$(python3 - "$work/V4-MODEL-CATALOGUE.json" "$bundle" <<'PY'
import json, sys
rows = [r for r in json.load(open(sys.argv[1]))["bundles"] if r["id"] == sys.argv[2]]
assert len(rows) == 1 and len(rows[0]["volumes"]) == 2
for r in [rows[0]["index"], *rows[0]["volumes"]]:
    print(r["name"], r["bytes"], r["sha256"])
PY
)
    while read -r name bytes digest; do
        grep -Fx "$digest  $name" "$work/V4-MODEL-SHA256SUMS.txt"
        fetch "$name" "$bytes" "$digest"
        # Signature files are tiny detached signatures, bounded by 1KiB.
        curl --fail --location --silent --show-error --max-time 60 --max-filesize 1024 "$release/$name.minisig" -o "$work/$name.minisig"
        verify_signature "$name"
    done <<< "$rows"
}
install_bundle() {
    local bundle="$1" destination="$2" digest bytes
    bytes=$(python3 - "$bundle" <<'PY'
import sys
sys.path.insert(0, "scripts")
from package_v4_profiles import catalogue_plan
plan = catalogue_plan(sys.argv[1])
entries = {m.destination: m.payload for v in plan.volumes for m in v.members.values()}
print(sum(entry.size for entry in entries.values()))
PY
)
    require_space "$bytes"
    digest=$(awk -v name="$bundle-index.json" '$2==name {print $1}' "$work/V4-MODEL-SHA256SUMS.txt")
    docker run --rm --network none "${mounts[@]}" "$helper" python3 /src/scripts/package_v4_profiles.py --offline --bundle "$bundle" install \
        --index "/inputs/$bundle-index.json" --index-sha256 "$digest" --signature "/inputs/$bundle-index.json.minisig" \
        --public-key /src/models/gigastt-release-minisign.pub --destination "/inputs/$destination"
    chmod -R a+rX "$work/$destination"
    find "$work/$destination" -type f -print0 | sort -z | xargs -0 sha256sum
    check_disk 0
}
# The CTC-as-Multilingual control rejects the signed CTC-only artifact role
# before model loading; require both the exact typed context and role error.
require_ctc_wrong_family_rejection() {
    local rc="$1" diagnostic="$2"
    test "$rc" -eq 1 || return 1
    grep -Fxq 'Error: invalid Multilingual-v2 streaming manifest' <<< "$diagnostic" || return 1
    grep -Eq '^[[:space:]]+[0-9]+ \| \[artifacts\.e2e_ctc\]$' <<< "$diagnostic" || return 1
    grep -Fq 'unknown variant `e2e_ctc`, expected one of' <<< "$diagnostic"
}
# Each ML negative case has a distinct validated loader stage. A generic I/O,
# registry, or runtime error does not establish rejection of the intended input.
require_multilingual_rejection() {
    local label="$1" rc="$2" file_path="$3" diagnostic="$4"
    test "$rc" -eq 1 || return 1
    case "$label" in
        ml-missing-pack)
            grep -Fxq 'Error: Multilingual-v2 native streaming pack root is unavailable' <<< "$diagnostic" || return 1
            grep -Eq '^[[:space:]]+No such file or directory \(os error 2\)$' <<< "$diagnostic"
            ;;
        ml-mismatched-native)
            grep -Fxq 'Error: invalid Multilingual-v2 streaming manifest' <<< "$diagnostic" || return 1
            grep -Eq '^[[:space:]]+[0-9]+ \| \[artifacts\.encoder\]$' <<< "$diagnostic" || return 1
            grep -Fq 'unknown variant `encoder`, expected one of' <<< "$diagnostic"
            ;;
        ml-mismatched-family)
            grep -Fxq "Error: model load error at $file_path" <<< "$diagnostic" || return 1
            grep -Eq '^[[:space:]]+0: invalid versioned model pack manifest$' <<< "$diagnostic" || return 1
            grep -Eq '^[[:space:]]+[0-9]+ \| abi = "multilingual_v2_rnnt_split_v1"$' <<< "$diagnostic" || return 1
            grep -Fq 'unknown variant `multilingual_v2_rnnt_split_v1`, expected `v4_rnnt_split_v1`' <<< "$diagnostic"
            ;;
        *) return 1 ;;
    esac
}
# Startup rejection must be from the application, not Docker or timeout.
reject_supplemental() {
    local label="$1" rc=0
    shift
    timeout 45s docker run --rm --network none --name "$negative" "$@" > "$work/rejection.log" 2>&1 || rc=$?
    cat "$work/rejection.log"
    if [[ "$label" == ctc-as-multilingual ]]; then
        require_ctc_wrong_family_rejection "$rc" "$(cat "$work/rejection.log")"
    elif [[ "$label" == ml-* ]]; then
        require_multilingual_rejection "$label" "$rc" /models/file "$(cat "$work/rejection.log")"
    else
        test "$rc" -eq 1
        grep -Ei 'model load error|model.*manifest|stream.*pack' "$work/rejection.log"
    fi
    printf '%s: explicit application rejection\n' "$label"
}
require_memory_events() {
    local peak="$1" limit="$2" events="$3"
    [[ "$peak" =~ ^[0-9]+$ ]] || return 1
    test "$peak" -gt 0 || return 1
    test "$peak" -le "$limit" || return 1
    test "$(awk '$1=="oom" {print $2}' <<< "$events")" = 0 || return 1
    test "$(awk '$1=="oom_kill" {print $2}' <<< "$events")" = 0 || return 1
}
run_profile() {
    local profile_name="$1" memory_gib="$2" available_gib="$3" file_dir="$4" native_dir="$5"
    shift 5
    local limit=$((memory_gib * 1024 ** 3))
    local args=(serve --host 127.0.0.1 --port 9876 --model-precision fp32 --transcript-style raw
                --encoder-intra-threads 1 --pool-size 1 --pool-min-size 1 --execution-provider cpu
                --model-dir /models/file --v4-mkl-runtime-dir /runtime/mkl --v4-streaming-future-context-ms 320)
    local volume=(--mount "type=bind,source=$work/$file_dir,target=/models/file,readonly"
                  --mount "type=bind,source=$work/$native_dir,target=/models/native,readonly"
                  --mount "type=bind,source=$work/runtime,target=/runtime/mkl,readonly")
    local cap=(--memory "$limit" --memory-swap "$limit")
    local missing_label=missing-pack native_label=mismatched-native wrong_label=ctc-as-multilingual
    if [[ "$profile_name" == mlv2 ]]; then
        missing_label=ml-missing-pack
        native_label=ml-mismatched-native
        wrong_label=ml-mismatched-family
    fi
    # No inference until both complete readonly pack mount paths are available.
    check_memory "$available_gib"
    reject_supplemental "$missing_label" "${cap[@]}" "$image" "${args[@]}" "$@" --v4-streaming-model-dir /models/native
    check_memory "$available_gib"
    reject_supplemental "$native_label" "${cap[@]}" "${volume[@]}" "$image" "${args[@]}" "$@" --v4-streaming-model-dir /models/file
    check_memory "$available_gib"
    local wrong=(--model-family gigaam_v4 --model-head rnnt)
    if [[ "$profile_name" == ctc ]]; then
        wrong=(--model-family gigaam_multilingual_v2 --model-head rnnt --language-hint ru)
    fi
    reject_supplemental "$wrong_label" "${cap[@]}" "${volume[@]}" "$image" "${args[@]}" "${wrong[@]}" --v4-streaming-model-dir /models/native
    check_memory "$available_gib"
    docker run -d --network none --name "$server" "${cap[@]}" "${volume[@]}" "$image" "${args[@]}" "$@" --v4-streaming-model-dir /models/native
    test "$(docker inspect --format '{{.HostConfig.NetworkMode}} {{.HostConfig.Memory}} {{.HostConfig.MemorySwap}}' "$server")" = "none $limit $limit"
    test "$(docker inspect --format '{{range .Mounts}}{{.Destination}}={{.RW}} {{end}}' "$server" | tr ' ' '\n' | sort | grep -v '^$')" = $'/models/file=false\n/models/native=false\n/runtime/mkl=false'
    test "$(docker exec "$server" cat /sys/fs/cgroup/memory.max)" -eq "$limit"
    test "$(docker exec "$server" cat /sys/fs/cgroup/memory.swap.max)" -eq 0
    docker run --rm --network "container:$server" --mount "type=bind,source=$source_root,target=/src,readonly" "$helper" \
        python3 /src/scripts/check-v4-container-consumer.py http://127.0.0.1:9876 /src/crates/gigastt/tests/fixtures/golos_00.wav --profile "$profile_name"
    local peak events
    peak=$(docker exec "$server" cat /sys/fs/cgroup/memory.peak)
    events=$(docker exec "$server" cat /sys/fs/cgroup/memory.events)
    printf '%s memory.peak=%s memory.events:\n%s\n' "$profile_name" "$peak" "$events"
    require_memory_events "$peak" "$limit" "$events"
    docker stats --no-stream "$server"
    docker stop --time 15 "$server"
    test "$(docker inspect --format '{{.State.ExitCode}} {{.State.OOMKilled}}' "$server")" = '0 false'
    docker logs "$server"
    docker rm "$server"
    printf 'Verified supplemental container profile %s\n' "$profile_name"
}

run_supplemental() {
    mounts=(--user "$(id -u):$(id -g)" --mount "type=bind,source=$source_root,target=/src,readonly" --mount "type=bind,source=$work,target=/inputs")

    check_disk $((16 * 1024 ** 3))
    check_memory 7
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
    ml_file=gigaam-multilingual-v2-rnnt-fp32-cpu-file-v1
    ml_native=gigaam-multilingual-v2-rnnt-fp32-cpu-native-v1
    fetch_bundle "$ctc"
    install_bundle "$ctc" ctc
    run_profile ctc 6 7 ctc/file ctc/native --model-family gigaam_v4 --model-head ctc
    # Remove only this invocation's retired CTC pack/archives after preserving pins
    # and actual consumer results in the CI log.
    rm -rf -- "$work/ctc"
    rm -- "$work/$ctc"-index.json{,.minisig} "$work/$ctc"-part{01,02}-of02.tar.gz{,.minisig}
    check_memory 14
    fetch_bundle "$ml_file"
    fetch_bundle "$ml_native"
    install_bundle "$ml_file" ml-file
    install_bundle "$ml_native" ml-native
    run_profile mlv2 13 14 ml-file/file ml-native/native --model-family gigaam_multilingual_v2 --model-head rnnt --language-hint ru
}
