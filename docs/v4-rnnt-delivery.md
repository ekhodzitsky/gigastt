# GigaAM v4 RNNT FP32 CPU bundle

The versioned `gigaam-v4-rnnt-fp32-cpu-v1` bundle contains two separate
verified model directories, `file/` and `native/`, each with its own
manifest. Both include the raw and e2e heads. Use `file/` alone for file
transcription; the native WebSocket listener additionally takes `native/`.
The measured v1 archive is 1.22 GB compressed and 1.93 GB unpacked
(decimal GB), excluding the application and the separate MKL runtime. It never replaces the default v3 INT8 models or
changes what `gigastt download` does.

This is the initial opt-in Linux x86-64 GNU/glibc profile, measured with one
CPU inference thread. It requires a `gigastt` binary built with the
`v4-mkl` feature and the separately prepared, exact
[oneMKL runtime](v4-pack-validation.md#optional-experimental-cpu-acoustic-frontend).
Nothing in this bundle downloads, bundles, or installs Intel binaries.
INT8/weight-only, VAD, other execution providers and default migration
are not part of this profile. Build the feature explicitly if your binary
does not include it: `cargo build --locked --release -p gigastt --features v4-mkl`.

## Build from qualified local exports

Use Rust/Cargo on Linux/glibc with a filesystem supporting atomic
no-replace rename. Give the packager the directories holding the exact
[full-context](v4-pack-validation.md) and
[cached streaming](v4-streaming-pack.md) role files. It does not export,
quantize, run inference, or modify those source directories.

```sh
cargo run --quiet --release --locked --manifest-path scripts/models/model-pack-tools/Cargo.toml --bin package-v4-rnnt -- --offline build \
  --file-dir /path/to/qualified-file \
  --stream-dir /path/to/qualified-native \
  --output-dir /path/to/new-output
```

The output contains `gigastt-gigaam-v4-rnnt-fp32-cpu-v1.tar.gz` and
`SHA256SUMS.txt`. Fixed USTAR member order, headers and zero padding and a
gzip header without a timestamp or input name produce repeatable bytes with
the same Rust/zlib toolchain. Each required export is hashed while writing.
The archive contains the versioned
[catalogue](../models/gigaam-v4-rnnt-fp32-cpu-v1.json) as
`PROVENANCE.json`, per-file `SHA256SUMS`, and the upstream MIT notice.
The streaming state/config metadata is pinned and remains unmodified; no
external tensor files, fused advance graph, model checkpoint, audio,
or machine-specific data are included.

## Verify and install

Build from this source for the explicit CLI installer on GNU Linux x86-64.
The published v2.23.0 application predates `download --pack`. The signed
model bundle is from v2.23.0. Make `minisign`
available on `PATH`:

```sh
gigastt download --pack gigaam-v4-rnnt-fp32-cpu-v1 \
  --destination "$HOME/.local/share/gigastt/v4-rnnt-fp32-cpu-v1"

gigastt --offline download --pack gigaam-v4-rnnt-fp32-cpu-v1 \
  --archive ./gigastt-gigaam-v4-rnnt-fp32-cpu-v1.tar.gz \
  --destination "$HOME/.local/share/gigastt/v4-rnnt-fp32-cpu-v1"
```

Choose one command and a destination that does not exist. The application
ships the official archive digest, detached signature and trusted release
key. It applies the same strict verification as the source tooling and publishes
the `file/` and `native/` directories together after verification. The
online command stages the download on the destination filesystem. A local
archive is verified without network access. Use the legacy download flags
and JSON progress with the legacy model route. Provision the verified MKL
runtime separately before running inference.

For manual installation or release verification, the signed
[v2.23.0 combined release](https://github.com/ekhodzitsky/gigastt/releases/tag/v2.23.0)
contains [gigastt-gigaam-v4-rnnt-fp32-cpu-v1.tar.gz](https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0/gigastt-gigaam-v4-rnnt-fp32-cpu-v1.tar.gz)
([detached signature](https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0/gigastt-gigaam-v4-rnnt-fp32-cpu-v1.tar.gz.minisig)). See the
[combined release verification guide](verifying-releases.md#combined-fp32-v4-model-and-application-delivery)
for the application asset, signed catalogue, benchmark receipt, checksum
manifest and trusted public key. Use the matching v2.23.0 source tree for
the installer scripts below.

The approved archive SHA-256 is
`7894659c91616154b253eb066309c9e2a34a6d24f4efdf682b40d748c414c2d3` (1,219,839,612 bytes).
Verify it against the authenticated signed model checksum manifest and verify
the detached signature itself. A matching checksum obtained only from an
untrusted mirror is not distributor authentication. Use an independently
trusted key, such as the [project release key](../models/gigastt-release-minisign.pub)
verified by the documented fingerprint.

Set the online installer URL explicitly:

```sh
ARCHIVE_URL=https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0/gigastt-gigaam-v4-rnnt-fp32-cpu-v1.tar.gz
ARCHIVE_SHA256=7894659c91616154b253eb066309c9e2a34a6d24f4efdf682b40d748c414c2d3
curl --fail --location "$ARCHIVE_URL.minisig" --output archive.minisig
minisign -Vm V4-MODEL-SHA256SUMS.txt -p gigastt.pub
```

The last command assumes the signed checksum manifest, its detached signature
and the independently trusted key have been obtained as described in the guide.
For a local archive, download it explicitly, run
`minisign -Vm gigastt-gigaam-v4-rnnt-fp32-cpu-v1.tar.gz -p gigastt.pub`
with the corresponding signature alongside it, and use the offline installer
below. The online installer verifies the supplied archive signature itself.

```sh
# From an authenticated channel (64 hexadecimal characters):
# ARCHIVE_SHA256=...
cargo run --quiet --release --locked --manifest-path scripts/models/model-pack-tools/Cargo.toml --bin package-v4-rnnt -- --offline install \
  --archive /path/to/gigastt-gigaam-v4-rnnt-fp32-cpu-v1.tar.gz \
  --sha256 "$ARCHIVE_SHA256" --destination "$HOME/.local/share/gigastt/v4-rnnt-fp32-cpu-v1"

# Online alternative: explicitly opt in to the distributor's HTTPS URL.
cargo run --quiet --release --locked --manifest-path scripts/models/model-pack-tools/Cargo.toml --bin package-v4-rnnt -- download \
  --url "$ARCHIVE_URL" --sha256 "$ARCHIVE_SHA256" \
  --signature ./archive.minisig --public-key ./gigastt.pub \
  --destination "$HOME/.local/share/gigastt/v4-rnnt-fp32-cpu-v1"
```

Supply both signature options together or omit both. The helper invokes
`minisign` only when requested. Its built-in catalogue checks every
required member regardless of the caller's outer archive hash or signature.
It rejects extra members, links, incorrect lengths, corrupt bytes and
unsupported compression/metadata. The destination must not already exist,
including as an empty directory. Publication is a single atomic no-replace
rename after the whole bundle verifies. Use a versioned destination in a
directory you own; do not point it at the legacy model cache. No source
archives or previous installations are removed. `--offline` (or
`GIGASTT_OFFLINE=1`) rejects `download`; local `build` and `install`
never access the network.

Use the production release signatures, not locally generated test signatures.
A Git tag by itself is not evidence that an artifact was published or signed.

## Run explicitly

```sh
PACK="$HOME/.local/share/gigastt/v4-rnnt-fp32-cpu-v1"
# MKL_RUNTIME is your separately constructed, verified runtime directory.
gigastt --offline transcribe recording.wav --model-dir "$PACK/file" \
  --model-family gigaam_v4 --model-head rnnt --model-precision fp32 \
  --transcript-style e2e --v4-mkl-runtime-dir "$MKL_RUNTIME" --format json

gigastt --offline serve --host 127.0.0.1 --model-dir "$PACK/file" \
  --model-family gigaam_v4 --model-head rnnt --model-precision fp32 \
  --transcript-style e2e --v4-mkl-runtime-dir "$MKL_RUNTIME" \
  --v4-streaming-model-dir "$PACK/native" --v4-streaming-future-context-ms 320
```

The file route has a 30-second limit; it does not silently split longer audio.

File word timestamps follow the first and last spoken token. Punctuation-only
tokens at a word's edges still appear in the text and contribute to word
confidence. A token containing both speech and punctuation keeps its original
frame. Punctuation-only word groups retain their original intervals. The
first spoken token sets the onset even when a bare SentencePiece delimiter
has an earlier frame. Segment confidence uses word durations as weights, so
changing those durations can change the segment score.

Use the explicit [native WebSocket protocol](api.md#websocket--streaming) for 16 kHz mono PCM16,
contexts 160/320/640 ms, and explicit Stop. The option does not change legacy
WebSocket negotiation or add automatic endpointing.

## What was measured

On one Linux/glibc test host, the exact CPU profile passed 20 file requests
and 12 real-time-paced native WebSocket sessions in raw and e2e styles.
File servers took about 4.32 s to become ready and peaked at 2.28 GiB RSS;
the dual-pack native server took 10.25 s and peaked at 3.37 GiB RSS.
REST request wall time was 0.100–0.101 times audio duration. The first
lexical WebSocket partial appeared after 1.18–4.74 s, and Stop-to-Final
was 70–198 ms on those fixed cases. Cold means a fresh process with local
files, not a cold disk. This small controlled cohort does not establish
general accuracy, language-switching quality, or machine-independent speed.

**Encoder context is not a word-visibility bound.** The native publisher
waits for a complete word boundary or Stop; sparse speech can hold a
trailing word even after raw token events appear. In two separate diagnostic
replays, individual protected words appeared 10–28 s later than in older v3
wire captures under a different transport. No unsupported target
`да`/`не` was observed in those four replays, but one human-labelled
source had a lexical substitution in both styles, and the old adverse
interval had no comparable native lexical event. The known phrase-loss examples were not recovered, and the
proposed weight-only conversion did not qualify. This bundle is
not a correction for the original v3 issues, not an INT8 release, and not a
default change.
