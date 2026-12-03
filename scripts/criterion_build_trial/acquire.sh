#!/usr/bin/env bash
set -euo pipefail
umask 077
python3 -B scripts/criterion_build_trial/barrier.py check-run
unset GH_TOKEN CARGO_NET_OFFLINE
[[ "$ImageOS/$ImageVersion" == "$EXPECTED_IMAGE" ]]
[[ "$(stat -c %d "$RUNNER_TEMP")" == "$(stat -c %d "$GITHUB_WORKSPACE")" ]]
df -B1 --output=avail "$RUNNER_TEMP" | tail -1 | tr -d ' ' > "$RUNNER_TEMP/criterion-free-bytes"
case "$LANE" in
    serial) roles=(base candidate);;
    base-lane) roles=(base);;
    candidate-lane) roles=(candidate);;
    *) exit 1;;
esac
private="$RUNNER_TEMP/criterion-build-inputs"
mkdir "$private"
rustup toolchain install "$RUSTUP_TOOLCHAIN" --profile minimal
tools="$(dirname "$(rustup which rustc --toolchain "$RUSTUP_TOOLCHAIN")")"
printf '%s  %s\n' \
  f5feea24962b670205ff7e8d9d465e4a2444f8e5b741beb063d3060d09c40f7f "$tools/cargo" \
  4b5fa0c9e8728ad557ac46724cfeee63b8e5849dd3c3e93f9f21ff32967730df "$tools/rustc" \
  | sha256sum --check --quiet
bash scripts/install-ci-prerequisites.sh
bash scripts/criterion_build_trial/install-age.sh "$RUNNER_TEMP/criterion-age"
if [[ "$LANE" == base-lane ]]; then
    "$RUNNER_TEMP/criterion-age/age-keygen" -pq=false -o "$private/recipient.key" 2>"$private/recipient-keygen.stderr"
    "$RUNNER_TEMP/criterion-age/age-keygen" -y "$private/recipient.key" > "$private/recipient.txt"
fi
archive="$private/ort.tar.lzma2"
curl --disable --proto '=https' --fail --silent --show-error --retry 0 \
     --max-time 120 --max-filesize 268435456 -o "$archive" \
     'https://cdn.pyke.io/0/pyke:ort-rs/ms@1.31.0/x86_64-unknown-linux-gnu.tar.lzma2'
printf '%s  %s\n' 02aac0d3b4927026292088986d7a377c657c88761b1c068be217a67b35447678 "$archive" |
    sha256sum --check --quiet
role_args=()
for role in "${roles[@]}"; do
    acquisition="$private/cargo-$role"
    mkdir "$acquisition" "$private/public-home-$role"
    env -i HOME="$private/public-home-$role" CARGO_HOME="$acquisition" LANG=C \
        PATH="$tools:/usr/bin:/bin" CARGO_HTTP_TIMEOUT=30 CARGO_NET_RETRY=0 \
        "$tools/cargo" fetch --locked --target x86_64-unknown-linux-gnu
    role_args+=("--$role-acquisition" "$acquisition")
done
python3 -B scripts/criterion_build_trial/prepare.py \
    --repo "$GITHUB_WORKSPACE" --admission "$GITHUB_WORKSPACE/scripts/criterion_build_trial" \
    --tool-bin "$tools" --ort "$archive" --lane "$LANE" --jobs 4 \
    --evidence "$RUNNER_TEMP/criterion-build-private" "${role_args[@]}"
