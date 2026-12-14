#!/usr/bin/env bash
# Only registry dependencies can use the compiler cache. Never cache project targets.
set -euo pipefail

cache_root=$(mktemp -d "${RUNNER_TEMP:?}/gigastt-compiler.XXXXXX")
name=sccache-v0.21.0-x86_64-unknown-linux-musl
archive="$cache_root/$name.tar.gz"
curl --fail --silent --show-error --location --retry 2 --connect-timeout 10 --max-time 60 --max-filesize 10586771 \
    "https://github.com/mozilla/sccache/releases/download/v0.21.0/$name.tar.gz" -o "$archive"
echo "178e37c0b0d48f8f95f72b6ea9e1f2c1327be93822dc98de36d25c851dc65c80  $archive" | sha256sum --check
tar -xzf "$archive" -C "$cache_root" --strip-components=1 "$name/sccache"

export SCCACHE_DIR="$RUNNER_TEMP/gigastt-registry" SCCACHE_CACHE_SIZE=2G
# The measurement phase can outlast the default idle timeout. Each job is bounded to one hour.
export SCCACHE_IDLE_TIMEOUT=7200
export SCCACHE_SERVER_PORT=46385
export RUSTC_WRAPPER="$cache_root/registry-rustc"
cat > "$RUSTC_WRAPPER" <<'WRAPPER'
#!/usr/bin/env bash
case "${CARGO_MANIFEST_DIR:-}" in
    "${CARGO_HOME:-$HOME/.cargo}"/registry/src/*) ;;
    *) exec "$@" ;;
esac

# These versions use OUT_DIR to include generated Rust. Keep content and native
# library hashes in the key, but remove the per-revision target directory.
case "${CARGO_PKG_NAME:-}@${CARGO_PKG_VERSION:-}" in
    tract-linalg@0.23.8|serde@1.0.230|serde_core@1.0.230|serde_json@1.0.157|thiserror@2.0.21)
        if [[ ${OUT_DIR:-} == /*/release/build/"$CARGO_PKG_NAME"-*/out ]]; then
            export SCCACHE_BASEDIRS="${OUT_DIR%/release/build/*}"
            export SCCACHE_BASEDIRS_VERBATIM_ENV_DEPS=CARGO_MANIFEST_DIR,CARGO_MANIFEST_PATH
        fi
        ;;
esac
exec "${0%/*}/sccache" "$@"
WRAPPER
chmod +x "$RUSTC_WRAPPER"
"$cache_root/sccache" --start-server
trap '"$cache_root/sccache" --stop-server' EXIT
"$@"
