# Supplemental GigaAM FP32 CPU model delivery

Use these versioned bundles only with a matching GNU/Linux x86-64 glibc build
with the optional `v4-mkl` feature and the separately qualified oneMKL
2024.2.0 sequential LP64 runtime. The existing
[RNNT v1 bundle and installer](v4-rnnt-delivery.md) are unchanged. The default
v3 INT8 model selection, `gigastt download`, legacy WebSocket protocol and
existing caches are not changed by installing these optional packs.

## Supported scope

The checked-out source provides the following explicit CPU FP32 profiles. The
file head/style and streaming graph are selected separately, with no provider,
family, precision or protocol fallback. An unsupported combination is rejected.

| Profile | Full-context file (up to 30 s) | Native cached WebSocket | Language/other limits |
|---|---|---|---|
| [GigaAM v4 RNNT](v4-rnnt-delivery.md) | CLI, Rust, REST, SSE, OpenAI, jobs; dedicated C/Node/UniFFI file bindings | 1.4; Go/TypeScript native client option | Raw/e2e, Russian/English |
| [GigaAM v4 CTC](v4-ctc-pack.md) | CLI, Rust, REST, SSE, OpenAI, jobs | 1.4; Go/TypeScript native CTC head option | Raw/e2e, Russian/English; no new in-process language bindings |
| [GigaAM Multilingual-v2 RNNT](multilingual-v2.md) | CLI, Rust, REST, SSE, OpenAI, jobs | 1.5; explicit raw WebSocket dialect | Raw/e2e; typed language conditioning, not language detection; no new ML binding or typed Go/TypeScript integration |
| [GigaAM VAD](v4-gigaam-vad.md) | Optional raw v4 RNNT CLI and Rust library only; source up to 120 s, segments up to 30 s | Not supported | Separate sidecar; may omit speech, no universal quality improvement claim |

Native profiles support 160/320/640 ms encoder future context, mono 16 kHz
PCM16 live transport and explicit Stop. This is not a fixed word-publication
latency guarantee. Multilingual-v2 accepts `auto` and documented explicit
language tags; support for a conditioning tag is not proof of recognition
accuracy in that language. Exact author/runtime parity and representative
technical controls have been assessed, including distinct Russian, English,
Kazakh, Kyrgyz and Uzbek sources. The mixed-language test is a constructed
concatenation, not natural code-switch quality evidence. No experimental INT8,
accelerator or other-platform profile is shipped by these catalogues.

## Versioned local pack inventory

The [supplemental catalogue](../models/gigaam-v4-supplemental-fp32-v1/catalogue.json)
pins exact role descriptors, external index bytes, source/checkpoint revisions,
SHA-256 values and the upstream MIT notice. Sizes below are exact runtime
payload bytes, excluding packaging metadata, application and the separately
provisioned MKL runtime. Compressed sizes depend on the actual qualified build
and are listed in its generated index, not estimated here.

| Bundle ID | Runtime data | Volumes | Installed model path |
|---|---:|---:|---|
| `gigaam-v4-ctc-fp32-cpu-v1` | 1,903,882,079 bytes | 2 | `file/` and `native/` |
| `gigaam-multilingual-v2-rnnt-fp32-cpu-file-v1` | 3,118,891,325 bytes | 2 | `file/` |
| `gigaam-multilingual-v2-rnnt-fp32-cpu-native-v1` | 3,119,282,506 bytes | 2 | `native/` |
| `gigaam-v4-vad-fp32-cpu-v1` | 8,052,754 bytes | 1 | `sidecar/vad.onnx` |

Multilingual-v2 file and native packs are distinct: a native server requires
both corresponding installations. They contain exactly 501 or 532 verified
external initializer files respectively, with original flat ONNX locations
unchanged. The packager uses short canonical USTAR member aliases and an exact
trusted map to the long original names. It does not rewrite graphs or infer
paths from the archive. CTC and VAD graphs are inlined; fused token-only/advance
exports, checkpoints and MKL binaries are not included.

## Build and reproduce from exact local exports

Use Python 3.11+ on Linux/glibc with a filesystem supporting atomic no-replace
rename. The tool accepts only the catalogue's qualified local runtime bytes.
It does not export, quantize, run inference or modify source directories.
For CTC, supply both exact qualified file/native directories:

```sh
python3 scripts/package_v4_profiles.py --offline \
  --bundle gigaam-v4-ctc-fp32-cpu-v1 build \
  --file-dir /path/to/qualified-ctc-file --native-dir /path/to/qualified-ctc-native \
  --output-dir /path/to/new-archives
```

For each Multilingual-v2 bundle use only its corresponding `--file-dir` or
`--native-dir`. For VAD use only `--sidecar-dir` pointing at the directory
containing the exact `vad.onnx`. The output contains numbered `.tar.gz`
volumes, canonical `index.json` (outer SHA-256/size for every volume in order)
and `index.sha256`. Fixed volume bounds, member order, USTAR headers, zero
padding and gzip metadata give repeatable archive bytes on the same
Python/zlib toolchain. Raw tar size is at most 1.7 GB per volume; compressed
size is bounded at 2 GB (decimal).

A deterministic second build can stream directly to SHA-256 and a byte counter
without creating duplicate large archives. Give `reproduce` the same explicit
source directories, `--index /path/to/new-archives/index.json` and
`--index-sha256` from the trusted index digest. This compares exact compressed
bytes by SHA-256 and size, not just model-file hashes.

## Verify and install, including offline

There is no implicit supplemental download. The first combined v2.23.0
application/model release is prepared with the following exact assets. These
versioned URLs become available only after the signed release is published.
The index SHA-256 values are pinned in the
[release catalogue](../models/v4-release-manifest.json); each index binds all
its volume names, sizes and SHA-256 values.

| Bundle | Index and signature | Volumes and signatures |
|---|---|---|
| `gigaam-v4-ctc-fp32-cpu-v1` | [index](https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0/gigaam-v4-ctc-fp32-cpu-v1-index.json) · [signature](https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0/gigaam-v4-ctc-fp32-cpu-v1-index.json.minisig) | [part 1](https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0/gigaam-v4-ctc-fp32-cpu-v1-part01-of02.tar.gz) · [signature 1](https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0/gigaam-v4-ctc-fp32-cpu-v1-part01-of02.tar.gz.minisig) · [part 2](https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0/gigaam-v4-ctc-fp32-cpu-v1-part02-of02.tar.gz) · [signature 2](https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0/gigaam-v4-ctc-fp32-cpu-v1-part02-of02.tar.gz.minisig) |
| `gigaam-multilingual-v2-rnnt-fp32-cpu-file-v1` | [index](https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0/gigaam-multilingual-v2-rnnt-fp32-cpu-file-v1-index.json) · [signature](https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0/gigaam-multilingual-v2-rnnt-fp32-cpu-file-v1-index.json.minisig) | [part 1](https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0/gigaam-multilingual-v2-rnnt-fp32-cpu-file-v1-part01-of02.tar.gz) · [signature 1](https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0/gigaam-multilingual-v2-rnnt-fp32-cpu-file-v1-part01-of02.tar.gz.minisig) · [part 2](https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0/gigaam-multilingual-v2-rnnt-fp32-cpu-file-v1-part02-of02.tar.gz) · [signature 2](https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0/gigaam-multilingual-v2-rnnt-fp32-cpu-file-v1-part02-of02.tar.gz.minisig) |
| `gigaam-multilingual-v2-rnnt-fp32-cpu-native-v1` | [index](https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0/gigaam-multilingual-v2-rnnt-fp32-cpu-native-v1-index.json) · [signature](https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0/gigaam-multilingual-v2-rnnt-fp32-cpu-native-v1-index.json.minisig) | [part 1](https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0/gigaam-multilingual-v2-rnnt-fp32-cpu-native-v1-part01-of02.tar.gz) · [signature 1](https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0/gigaam-multilingual-v2-rnnt-fp32-cpu-native-v1-part01-of02.tar.gz.minisig) · [part 2](https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0/gigaam-multilingual-v2-rnnt-fp32-cpu-native-v1-part02-of02.tar.gz) · [signature 2](https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0/gigaam-multilingual-v2-rnnt-fp32-cpu-native-v1-part02-of02.tar.gz.minisig) |
| `gigaam-v4-vad-fp32-cpu-v1` | [index](https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0/gigaam-v4-vad-fp32-cpu-v1-index.json) · [signature](https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0/gigaam-v4-vad-fp32-cpu-v1-index.json.minisig) | [part 1](https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0/gigaam-v4-vad-fp32-cpu-v1-part01-of01.tar.gz) · [signature 1](https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0/gigaam-v4-vad-fp32-cpu-v1-part01-of01.tar.gz.minisig) |

Obtain the chosen index SHA-256 from the authenticated signed catalogue and
[model checksum manifest](verifying-releases.md#combined-fp32-v4-model-and-application-delivery).
Verify the corresponding minisign signatures with the independently trusted
release key. A checksum obtained only from an untrusted mirror is not
distributor authentication. To install offline, save the release index and all
its volumes alongside one another under the exact volume names, verify each
signature and checksum, and pass the saved index path to the installer below.
The release index has a unique name; its bytes are those of the generated
canonical index. For example, after publication:

```sh
INDEX_URL=https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0/gigaam-v4-ctc-fp32-cpu-v1-index.json
INDEX_SHA256=0a0f21cda7d42043d6c70d1a40f32117156f385c78ddf96291570b25acc13657
curl --fail --location "$INDEX_URL" --output index.json
curl --fail --location "$INDEX_URL.minisig" --output index.json.minisig
minisign -Vm index.json -p gigastt.pub
```

Supply the trusted digest as shown below. The download alternative resolves
the exact volume names from the authenticated index relative to its HTTPS URL.
Use the separate [release verification guide](verifying-releases.md) for the
application archive, catalogue, signed checksum manifest and model signatures.

```sh
python3 scripts/package_v4_profiles.py --offline \
  --bundle gigaam-v4-ctc-fp32-cpu-v1 install \
  --index /path/to/new-archives/index.json --index-sha256 "$INDEX_SHA256" \
  --signature /path/to/index.minisig --public-key /path/to/trusted-minisign.pub \
  --destination "$HOME/.local/share/gigastt/v4-ctc-fp32-cpu-v1"
```

Supply both optional signature arguments together or omit both. Without them,
only the explicitly trusted digest and compiled-in payload pins are checked;
there is no cryptographic distributor signature verification. The index binds
all volume names, order, sizes and SHA-256 values. The installer verifies the
same regular local volume before and during extraction, canonical USTAR member
headers, exact member lengths and SHA-256, gzip termination and installed
regular-file closure. No path, link, PAX, sparse or extra member from an
archive is accepted. Every member is installed to its catalogue destination
under a single private staging tree, then the complete logical bundle is
published atomically without replacement. Partial or corrupt sets never replace
an existing destination. Keep private model and archive directories within
operator-controlled storage; allow space for archives plus one installed pack.

An explicitly opted-in online alternative replaces `--offline ... install
--index` with `... download --url "$INDEX_URL"` and otherwise uses the same
trusted index digest, signature options and destination. The URL must be HTTPS;
only the exact catalogue volume names located relative to that index URL are
requested. The index and all volumes are bounded and verified before install.
`--offline` and `GIGASTT_OFFLINE=1` forbid this command. Local build, reproduce
and install never access the network. The catalogue contains no public hosting
URL or production signing key; the tool does not publish or sign release assets.

## Select an installed pack

Use the explicit [v4 CLI](cli.md#explicit-v4-full-context-file-profile) and
[server profiles](api.md#explicit-v4-full-context-file-profile), selecting
`--model-head ctc` for CTC or `--model-family gigaam_multilingual_v2 --model-head rnnt`
for Multilingual-v2 and its explicit language hint if needed. Point
`--model-dir` at the installed `file/`, and the optional server
`--v4-streaming-model-dir` at the matching installed `native/`. Set `--model-precision
fp32`, `--transcript-style raw|e2e` and `--v4-mkl-runtime-dir` explicitly. For
VAD use the existing qualified raw RNNT file pack and `--v4-gigaam-vad-model`
with the separate installed `sidecar/vad.onnx`. Never point these installers at
legacy v3 model directories or assume an unsupported binding/mode falls back.


## Combined release preparation

The combined application release workflow for v2.23.0, after the completed
benchmark and receipt review, requires production signatures on all exact
model archives and indices. The versioned asset URLs above identify the
approved draft inventory; they are not evidence of actual publication. The signed tag-scoped catalogue, model checksums and sanitized
benchmark receipt identify the complete distribution; see
[release verification](verifying-releases.md#combined-fp32-v4-model-and-application-delivery).
Use an explicitly selected FP32 profile and independently sideload the qualified
MKL runtime. No qualified v4 INT8 artifact is available; the legacy INT8 default
is separate and unchanged.
