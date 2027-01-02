# gigastt-core

Core inference engine for [gigastt](https://github.com/ekhodzitsky/gigastt) — Russian (and optional multilingual) speech recognition powered by GigaAM v3 via ONNX Runtime. No server dependencies; no tokio runtime required for inference itself — embed it in any Rust application.

The standard ONNX runtime uses **prequantized INT8 bundles** (with floating-point
operators where required). Experimental ANE/Candle backends use converted assets;
see the [model guide](../../docs/models.md). Default `rnnt` / `e2e_rnnt` files come from GitHub Releases; `ml_ctc` / `ml_ctc_large` come from HuggingFace, as do the optional speaker-embedding and punctuation sidecars — the Silero VAD sidecar comes from GitHub (`snakers4/silero-vad`).

The v2.23.0 source also supports explicitly provisioned v4 RNNT, CTC and
Multilingual-v2 RNNT FP32 CPU file and native streaming profiles on the
qualified GNU Linux x86-64 host. The optional `v4-mkl` feature requires the
exact separately prepared MKL runtime. See [v4 delivery](../../docs/v4-supplemental-delivery.md)
for requirements and limitations; existing v3 defaults remain unchanged.

## Usage

The dependency examples target the v2.24.0 API. Use the registry pin below
when that crate version is available, or build the matching source workspace.
Registry package versions are independent of the GitHub application release.

```toml
[dependencies]
gigastt-core = "2.24"
```

```rust,ignore
use gigastt_core::inference::Engine;
use gigastt_core::model;

// Download the version-pinned INT8 bundle on first run (GitHub Releases)
let model_dir = model::default_model_dir();
model::ensure_model(&model_dir).await?;

// Default pool size is 2 (1 on Android); use load_with_pool_size to override
let engine = Engine::load(&model_dir)?;
// let engine = Engine::load_with_pool_size(&model_dir, 1)?;

let mut guard = engine.pool.checkout().await?;
let result = engine.transcribe_file("recording.wav", &mut guard)?;
println!("{}", result.text);
// guard is returned to the pool on drop
```

### Streaming recognition

`process_chunk` takes **16 kHz mono `f32` samples**, not PCM16 bytes. Convert
or resample before the call (the server does that on the WebSocket path).

```rust,ignore
use gigastt_core::inference::Engine;

let engine = Engine::load(&model_dir)?;
let mut guard = engine.pool.checkout().await?;
let mut state = engine.create_state(false);

// samples: &[f32], 16 kHz mono, any chunk length
let segments = engine.process_chunk(&samples, &mut state, &mut guard)?;
for seg in &segments {
    println!("[{}] {}", if seg.is_final { "final" } else { "partial" }, seg.text);
}

if let Some(tail) = engine.try_finish_stream(&mut state, &mut guard)? {
    println!("[final] {}", tail.text);
}
```

`try_finish_stream` decodes the pending sub-stride tail and reports failures.
`flush_state` alone only flushes already recognized state and is not an EOF decode.

Legacy live WebSocket WER is **not** batch-equal — buffered offline RNN-T,
not a native streaming AM. The optional v4 native profiles have a separate
stateful encoder and evaluation protocol. Numbers and protocol:
[docs/benchmarks.md](https://github.com/ekhodzitsky/gigastt/blob/main/docs/benchmarks.md#streaming-measurement-protocol).

## Features

Defaults (`diarization`, `net`, `async-pool`, `file-decode`, `quantize`) make
the engine work out of the box. For a lean embedded build that side-loads
INT8 models and feeds raw PCM, disable defaults:

```toml
gigastt-core = { version = "2.24", default-features = false }
```

That drops `tokio`, `reqwest`/HTTP, `symphonia`, `ryf`, `syom`, `unlace`, and the quantizer (`protoc`)
from the dependency graph. Opt features back in as needed.

| Feature | Default | Description |
|---|---|---|
| `net` | on | HTTP model download (`reqwest` + async fs); off → side-loaded models only |
| `async-pool` | on | async `Pool::checkout`; off → synchronous `checkout_blocking` only (no tokio runtime) |
| `file-decode` | on | file transcription via `ryf` (WAVE family: PCM/IEEE, G.711, G.722, GSM 06.10, ADPCM, RF64) + `syom` (AAC/ADTS, LATM/LOAS, M4A) + `symphonia` (MP3/OGG/FLAC, generic container probe) + `unlace` (supported Matroska AAC and WebM/Matroska Opus demux) + Opura (Opus packets); off → raw-PCM streaming only |
| `unlace` | off | historical alias enabling `file-decode`; strict WebM/Matroska Opus demuxing is now included |
| `legacy-webm-opus` | off | explicitly build the previous Symphonia WebM/Matroska Opus route; enables `file-decode` and takes precedence over `unlace` |
| `diarization` | on | includes `diarization-runtime` and Tract for the historical `SpeakerEncoder` file constructor |
| `diarization-runtime` | via `diarization` | speaker identification through the engine’s CPU ONNX Runtime pool and polyvoice clustering |
| `speaker-coreml` | off | enables `diarization-runtime` with optional [precompiled WeSpeaker](../../docs/speaker-attribution.md#optional-static-wespeaker-on-apple-silicon) on Apple Silicon |
| `quantize` | on | packaging-only INT8 rebuild from a local FP32 ONNX (`protoc` required) |
| `ort-load-dynamic` | off | link a system/vendored onnxruntime instead of the build-time download |
| `coreml` / `cuda` / `nnapi` | off | ORT execution providers (`coreml` / `cuda` are mutually exclusive) |
| `ane` / `candle` | off | non-ORT backends (Apple Neural Engine `.mlpackage` / Candle+Metal) |

The deprecated `extended-aac` feature remains a compatibility alias for
`file-decode`. AAC decoding is already included in standard file builds.
For lean builds, enable `file-decode` or its legacy alias to include Syom AAC.
With neither `file-decode` nor features that enable it selected, Syom stays
out of the build.

Opura parses Opus packets and decodes their frames at 48 kHz for mono and
stereo. Ogg and WebM share this path before resampling to 16 kHz.
Disabling `file-decode` excludes Opura. The previous decoder remains available
by rebuilding the previous release from its original lockfile.

CLI release archives and offline bundles include the complete Opura, Syom and
Unlace notices in `notices/opura-0.2.14/`, `notices/syom-0.10.3/` and
`notices/unlace-0.2.5/`. The offline
installer copies them under `<prefix>/share/doc/gigastt/notices/`. To stage the same files
for a custom distribution, run `cargo run --locked --manifest-path scripts/packaging/notice-tools/Cargo.toml --bin stage-opura-notices -- "$STAGE"`
from the source checkout.

## What's included

- **Inference engine** — ONNX Runtime session pool, Conformer encoder, RNN-T decoder + joiner (or greedy CTC on the multilingual heads)
- **Mel spectrogram** — 64 bins, FFT=320, hop=160, HTK scale
- **Tokenizer** — char vocab 34 (`rnnt`), BPE 1025 (`e2e_rnnt`), multilingual char 71 (`ml_ctc` / `ml_ctc_large`)
- **Audio loading** — WAVE family via `ryf` (PCM/IEEE, G.711, G.722, GSM 06.10, MS/IMA ADPCM, RF64/RIFX/Wave64); AAC/ADTS, LATM/LOAS, M4A via `syom`; MP3, OGG, FLAC and WebM/MKV via symphonia (Opus via Opura, supported Matroska AAC via Unlace + Syom); resampling via rubato
- **Model download** — streaming fetch with SHA-256 verification + atomic rename (Releases for default INT8; HuggingFace for CTC / sidecars)
- **Protocol types** — `ClientMessage`, `ServerMessage`, `TranscriptSegment` for WebSocket/REST

## Requirements

- Rust 1.101+ (edition 2024)
- `protoc` on PATH only when the `quantize` feature is on (`brew install protobuf` / `apt install protobuf-compiler`)

## License

MIT
