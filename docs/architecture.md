# Architecture

```
        Audio (PCM16 multi-rate · file containers · raw telephony codecs)
                  |
          Mel Spectrogram            64 bins, FFT=320, hop=160 @ 16 kHz
                  |
        Conformer Encoder (ONNX)     model-dependent geometry · CPU / accelerated backends
                  |
     ┌────────────┴────────────┐
     │                         │
  RNN-T (rnnt / e2e_rnnt)   CTC (ml_ctc / ml_ctc_large)
  decoder + joiner loop     greedy decode, encoder-only
     │                         │
     └────────────┬────────────┘
                  |
        Tokenizer (char 34 / BPE 1025 / multilingual 71)
                  |
     optional text postprocessing: ITN → punctuation
                  |
             transcript (+ optional word times / speaker labels)
```

VAD selects speech regions before ASR; hotword bias affects decoding. Optional
request paths include:

- **Speaker diarization** — WeSpeaker ResNet34 fbank embeddings + polyvoice clustering; opt-in per REST request (`?diarization=true`) or WS `Configure`. Offline matches word midpoints to turns; streaming assigns the latest turn to the current word tail.
- **Stereo channel-speakers** — `channels=split` / `--stereo-speakers` runs ASR per channel and labels `speaker_0` / `speaker_1` (mutually exclusive with ML diarization).
- **Jobs queue** — opt-in `--enable-jobs` async store for long-file / batch REST work.
- **Hot reload** — loopback-only `POST /v1/admin/reload` rebuilds the engine from the boot recipe, warms it, then swaps atomically (keeps the old engine on failure). The mapped encoder is shared; extra peak is unmeasured after mmap — keep headroom or restart on edge.

## Crates

gigastt is a **6-crate** Cargo workspace:

| Crate | Type | Purpose |
|---|---|---|
| [`gigastt-core`](../crates/gigastt-core) | lib (rlib) | Inference engine, model download, protocol types — **no server deps** |
| [`gigastt`](../crates/gigastt) | bin + lib | Server (axum HTTP/WS/SSE/jobs) + CLI |
| [`gigastt-quantize`](../crates/gigastt-quantize) | lib | Native Rust INT8 quantizer (packaging; optional feature on core) |
| [`gigastt-ffi`](../crates/gigastt-ffi) | lib (cdylib) | C-ABI FFI for Android / mobile embedding |
| [`gigastt-uniffi`](../crates/gigastt-uniffi) | lib (cdylib) | UniFFI bindings (Python wheels / Swift / Kotlin path) |
| [`gigastt-node`](../crates/gigastt-node) | lib (cdylib) | napi-rs Node.js / Electron binding |

For the APIs in v2.24.0, use the matching source workspace, or the registry pin `gigastt-core = "2.24"` once that crate version is available. Registry package versions and features can differ from the GitHub application release. For a lean embedded build, disable defaults (`default-features = false`) to drop `tokio` / `reqwest` / `symphonia` / `ryf` / `syom` / `unlace` / `opura` / polyvoice; opt capabilities back in via the `net`, `async-pool`, `file-decode`, `diarization`, and `quantize` features (`quantize` is packaging-only — the INT8 quantizer, not a runtime path).

The core's `transcript` module owns transcript value types independently of
inference state, the wire protocol and export formatting. Existing
`gigastt_core::inference` paths remain re-exports of the same types. Request
configuration, streaming commitment, and channel assembly still belong to
inference. This is a source-module boundary, **not** a separate Cargo crate:
`cargo test -p gigastt-core --lib transcript::` exercises model-free value
contracts, but compiles the core package and its selected runtime dependencies.

With `file-decode` (on by default), syom 0.10.3 handles AAC/ADTS,
LATM/LOAS, seekable M4A and bounded fragmented MP4. Symphonia retains
non-AAC MP4 and other Matroska codecs. Symphonia identifies the default
Matroska audio track with the existing generic probe (not subject to the
strict reader's header cap). Supported AAC tracks then use the strict Unlace
reader and Syom. Full decode verifies supported finite CRC scopes, and invalid
or unsupported container structure is rejected rather than retried.
A layout-only mono scan may stop early; it does not certify trailing CRCs.
Modern AAC requires explicit AudioSpecificConfig; the deprecated
MPEG2/LC and MPEG4/LC CodecIDs may instead specify a standard indexed
sample rate and mono/stereo layout. WebM/Matroska Opus also uses strict
Unlace demux by default; the `legacy-webm-opus` build feature restores the
previous Symphonia Opus route only. It takes precedence over the historical
`unlace` alias. See [Opus demuxing and migration](unlace.md). The deprecated `extended-aac`
feature remains a compatibility alias for `file-decode`. Prefer enabling
`file-decode` directly when using the core without its default features.
The shared PCM source uses bounded synchronous pull for ordinary seekable
M4A and bare ADTS; other AAC transports use a bounded worker. Bare ADTS can
feed complete contiguous access units together within its existing read buffer,
without decoding beyond the current logical block. Buffered ADTS
duration probing validates tags against the complete coded frame grid; path
probing leaves the duration unknown instead of reading the entire file.
Earlier opt-in decoder and balanced HTTP load comparisons were run on Linux
x86-64; broader platform and workload performance remain unqualified. That
decoder comparison measured higher peak RSS when splitting long stereo AAC
recordings.

Server surfaces (single process, one primary port unless metrics is enabled):

| Surface | Path | Notes |
|---|---|---|
| Liveness / readiness | `GET /health`, `GET /ready` | Bootstrap answers while the model loads |
| REST / SSE | `POST /v1/transcribe`, `/v1/transcribe/stream` | File upload |
| Models | `GET /v1/models` | Available model variants |
| OpenAI-compatible | `POST /v1/audio/transcriptions` | multipart `file` + `model` → `{"text":…}` |
| WebSocket | `GET /v1/ws` | Streaming partials/finals |
| Jobs | `/v1/jobs…` | Only when `--enable-jobs` |
| Admin | `POST /v1/admin/reload` | **Loopback peers only** |
| Metrics | `GET /metrics` | Separate `--metrics-listen` (default `127.0.0.1:9090`) |

The [v4 file server](../crates/gigastt/src/server/http/v4.rs) binds both enabled listeners before starting jobs.
Its [router](../crates/gigastt/src/server/http/v4/router.rs) applies admission and request limits.
The [runner](../crates/gigastt/src/server/http/v4/runner.rs) holds the file slot until native decoding ends, even after a timeout.
Custom `JobStore::subscribe` implementations use the bounded `JobEventSender` from
`gigastt::server::jobs::job_event_channel()`. Call `JobEventSender::publish`
under the job transition lock. The HTTP event format is unchanged.

### Application Rust safety

The server library, production CLI and core model-acquisition module forbid
local unsafe Rust. This does not audit dependencies or impose the same lint on
native inference backends. The download lock uses the standard library's
exclusive file lock on Unix. `--offline` disables subsequent model downloads
without mutating process environment; the existing `GIGASTT_OFFLINE` setting
continues to work. Legacy CLI environment tests retain a test-only exception;
new tests should use subprocess isolation instead.

Core also forbids local unsafe Rust in its error, export, text normalization,
lexicon, protocol, punctuation, transcript, VAD, SHA-256 and WordPiece modules.
The punctuation and VAD wrappers use the safe runtime interface; this does not
impose that lint on the native runtime implementation.

The quantizer library, UniFFI Rust library and binding generator, and their
local build scripts (where present) also forbid unsafe Rust. The Node binding
uses `deny(unsafe_code)` rather than `forbid` because napi-rs emits native
constructor registration; the Node build script forbids unsafe Rust.
The C ABI crate denies unsafe Rust and unsafe operations in unsafe functions,
with annotated exceptions at exported entry points and C ABI tests. Its opaque
handle registry forbids unsafe Rust. The [C header](../crates/gigastt-ffi/include/gigastt.h)
documents caller obligations for foreign buffers, strings and handles. These
lints cover first-party Rust, not the safety of dependencies or foreign callers.

## Models

The supported catalog, exact file sets, formatting policy and current bundle
sizes are documented in [Models](models.md). The default ONNX path loads
prequantized encoders; RNN-T convolutions and decoder/joiner remain floating
point. Multilingual CTC is encoder-only and has different output geometry and
vocabulary. No per-request language field changes the loaded head.

An explicit [FP32 E2E RNNT manifest](fp32-cpu.md) selects the original encoder
and checkpoint feature extraction for files. It retains greedy decoding and
does not change streaming feature extraction or the default INT8 profile.

Use [Languages](languages.md) and [Benchmarks](benchmarks.md) for measured
quality. Larger models and built-in formatting do not establish a universal
accuracy or speed advantage.

## File PCM boundary

The internal PCM source opens files or shared byte buffers, selects or mixes
channels, incrementally decodes and resamples to 16 kHz, and owns sample
position, source-frame limits, cancellation and end-of-stream handling.
The recognition window consumer owns geometry and overlap; flat decoding
does not construct a window policy. This is a reusable responsibility within
core, not a standalone codec library or a new Cargo package. Its current
output rate and duration/error semantics remain application contracts.

## Long recordings

Files over 30 seconds use independent overlapping windows: 24 seconds on CPU,
CoreML EP and CUDA, or 30 seconds on ANE, with a 2-second overlap. Each window
starts with a fresh decoder state. Overlap words are aligned by text, order and
time before merging; unmatched regions use the midpoint cut. VAD removes longer
pauses before windowing and maps word times back to the original recording.
Short files retain the single-pass path.

Changing window context can still change recognition. See
[long-form stitching](longform-stitching.md) for the policy, measurements and
reproduction commands.

## Hardware acceleration

| Platform | Feature flag | Execution Provider |
|---|---|---|
| macOS ARM64 (M1–M4) | `--features coreml` | CoreML + Neural Engine |
| Linux x86_64 + NVIDIA | `--features cuda` | CUDA 12+ |
| Android / ARM64 | `--features nnapi` | NNAPI (NPU/DSP) |
| macOS ARM64 | `--features ane` | Apple Neural Engine `.mlpackage` (bucketed file/live decoding; see [ane-backend.md](ane-backend.md)) |
| macOS ARM64 | `--features candle` | Candle/Metal, experimental parity (see [candle-backend.md](candle-backend.md)) |
| Any platform | _(default)_ | CPU |

`coreml` and `cuda` are mutually exclusive. `ane` and `candle` are each
mutually exclusive with the other and with `coreml`, `cuda`, and `nnapi`.
They select a separate backend rather than an ORT execution provider. `nnapi`
can be combined with the ORT `coreml` or `cuda` build features.

**CoreML path.** Dynamic-shape partitions can fail during prediction, so the
provider is restricted to static-shape subgraphs. Startup warmup tests actual
execution. With `--execution-provider auto`, provider failure can rebuild the
pool on CPU; an explicitly requested provider fails boot instead. Confirm the
provider returned by `/v1/models` before attributing a result to acceleration.
Historical speedups on older weights are not guarantees for current bundles.

## INT8 quantization

The optional `quantize` feature is a packaging tool, enabled by default for
the server binary. It requires local FP32 ONNX sources and `protoc`; normal
installation downloads already prepared models. Build the server without the
quantizer:

```sh
cargo build --release -p gigastt --no-default-features --features diarization-runtime
```

Omit `--features diarization-runtime` to also remove diarization. These builds have no
`quantize` subcommand or quantizer-specific protobuf build dependency, but
retain download, transcription, and serving from prepared models.

The accepted RNN-T recipe quantizes matrix weights while retaining floating
convolutions. The old all-ConvInteger recipe could
be both slower and less accurate. See the [quantization report](rnnt-quantization.md)
for the acceptance measurements and [quantizer crate](../crates/gigastt-quantize/README.md)
for the API. Quantization quality and resource costs must be measured per model.

## Air-gapped / offline builds

`ort`'s default `download-binaries` feature fetches a prebuilt onnxruntime over the
network at build time (verified by an embedded checksum) — outside `Cargo.lock`. The
"no cloud / full privacy" guarantee covers **runtime inference**, not the build. For
air-gapped builds, use the documented [`ort-load-dynamic` configuration](embedding-packaging.md)
and a compatible locally provisioned native library. Cargo dependencies and
other build inputs must also be available locally.
`protoc` must also be on `PATH` (the in-tree ONNX quantization pipeline regenerates
types via `prost-build`).
