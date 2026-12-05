# gigastt — agent guide

Read this guide before changing the repository. The product entry point is
[README.md](README.md); [docs/README.md](docs/README.md) indexes the maintained
references. Documentation follows the checked-out source, not necessarily the
latest package in every registry.

## Working rules

- Preserve unrelated user changes. Use an isolated worktree when the current
  checkout is dirty; do not delete untracked research or local model/data caches
  as repository cleanup.
- Read local `agents/backlog.md` and `agents/coding-principles.md` when present.
  They are ignored workstation instructions, not files required in a public clone.
- This project uses Backlog.md for local tracking. If configured, run
  `backlog instructions overview`, read the matching creation/execution/finalization
  guide, and mutate records through the CLI. Keep one logical task per PR.
- Keep internal planning identifiers and local tool state out of tracked files,
  branches, commits, tags and PR metadata. Describe what changed and why in English.
- Use the installed `rust-skills` instructions when writing, reviewing or
  refactoring Rust. Local skill installations are optional checkout tooling;
  load only relevant rules.
- Follow [Engineering rules](.github/CONTRIBUTING.md#engineering-rules) for
  module design, safety and verification, and
  [Pull requests](.github/CONTRIBUTING.md#pull-requests) for commit conventions.
- Never bypass Git hooks or weaken required checks to publish a change.

## Build and validation

Rust 2024, minimum Rust version in [Cargo.toml](Cargo.toml), stable toolchain.
Native build dependencies and OpenSSL setup are in
[Contributing](.github/CONTRIBUTING.md#development). Default builds fetch ONNX
Runtime at build time; offline inference does not imply an offline build.

```sh
git config core.hooksPath .githooks
cargo fmt --all --check
cargo test --workspace --lib --bins
cargo clippy --workspace --all-targets -- -D warnings
python3 scripts/check-docs-drift.py
python3 scripts/test_docs_drift.py
python3 scripts/check-publication.py
```

Always run the workspace unit/bin tests and Clippy before finishing a change.
The custom WER target runs only model-free checks by default. Corpus execution requires
explicit `--run`; use `--run --required` for the bundled quality gate.
Use explicit integration targets. Model-backed, load/soak, long-form and feature
checks are documented in [testing](docs/testing.md).

All GitHub workflows use manual `workflow_dispatch`; do not add automatic push,
PR, schedule or chained triggers. Dispatch only when requested. Required checks
still apply to merging and publishing; see
[manual CI operation](docs/performance-regressions.md#manual-ci-operation).

## Source map

| Area | Location |
|---|---|
| Core engine, decoding, audio and session pool | `crates/gigastt-core/src/inference/` |
| Model catalog, pinned downloads, caches | `crates/gigastt-core/src/model/` |
| Runtime traits and tensors | `crates/gigastt-core/src/runtime/` |
| Backend/provider selection | `crates/gigastt-core/src/runtime/ort/factory.rs` |
| Protocol types | `crates/gigastt-core/src/protocol/` |
| CLI, boot policy, HTTP/WS server | `crates/gigastt/src/` |
| Packaging-only ONNX quantizer | `crates/gigastt-quantize/` |
| C ABI / Node / UniFFI | `crates/gigastt-ffi/`, `crates/gigastt-node/`, `crates/gigastt-uniffi/` |
| Server client SDKs | `sdks/go/`, `sdks/js/` |
| Model-free and model-backed integration tests | `crates/gigastt/tests/` |
| Benchmark inputs, harnesses and evidence | `benchmark/` |

## Rust and API conventions

- Use `anyhow` for internal errors and typed `GigasttError` at the public API.
  Convert ORT errors to `RuntimeError` at the runtime seam.
- Use `tracing`, not `println!`, in library code.
- Keep execution-provider selection in `runtime/ort/factory.rs`, not inference.
  `runtime/factory.rs` defines the backend traits.
- Shared inference constants belong in `inference/mod.rs`; do not duplicate them.
- Test names use `test_<behavior>`. Do not silently replace an acceptance
  baseline.
- Preserve additive protocol compatibility. Do not remove or rename existing
  fields. A breaking wire change requires explicit versioning and integration
  coverage, not an implicit reinterpretation of the old message.
- Streaming blank-run duration: `serve --endpoint-silence-ms` /
  `GIGASTT_ENDPOINT_SILENCE_MS` (40–2000 ms, default 600), overridden by
  `configure.endpoint_silence_ms`; applies only to auto mode without VAD.
- Optional streaming CTC confirmation: `serve --stream-ctc-model-dir` /
  `GIGASTT_STREAM_CTC_MODEL_DIR`, absent by default. It requires a cached
  `ml_ctc_large` sidecar and the restricted CPU RNN-T configuration described in
  [the guide](docs/stream-ctc-confirmation.md); it does not change file decoding.
- Optional file zero context: `serve --jobs-file-zero-context` /
  `GIGASTT_JOBS_FILE_ZERO_CONTEXT`, off by default. Limited to native mono-routing
  CPU INT8 RNNT jobs, with the restrictions and bounded fallback in
  [long recordings](docs/long-recordings.md#experimental-jobs-zero-context).
- Keep CLI flags/env vars synchronized with [CLI](docs/cli.md), and endpoint
  behavior with [API](docs/api.md), [OpenAPI](docs/openapi.yaml) and
  [AsyncAPI](docs/asyncapi.yaml). Run the documentation drift check.
- Backend, model, codec and thread-policy changes require measured quality,
  speed and resources under the [acceptance policy](docs/performance-regressions.md).
  Dependency compatibility alone does not establish performance compatibility.

## Documentation and cleanup

Use [Models](docs/models.md) for model files and formatting policy,
[Architecture](docs/architecture.md) for component relationships and
[Deployment](docs/deployment.md) / [Runbook](docs/runbook.md) for operations.
Keep this guide focused on contributor rules rather than duplicating those
references' flag tables, benchmark numbers or dependency versions.

Historical measurements must retain provenance, raw evidence and limitations.
Never relabel a measured model revision as the current one, mix file and live
streaming metrics, or treat RSS and platform-specific physical footprint as the
same measure. Preserve data licenses and fixtures during cleanup.


The legacy single-file `transcribe` command supports opt-in model-based speaker
attribution with `--diarization` / `GIGASTT_DIARIZATION` (see
[CLI speaker attribution](docs/speaker-attribution.md#single-file-cli)).

### Optional v4 full-context file profile

GNU Linux x86-64 builds with the Cargo feature `v4-mkl` can opt in to the
qualified bilingual v4 RNNT or CTC, or Multilingual-v2 RNNT FP32 pack for
`serve` and `transcribe` with:

- `--model-family` / `GIGASTT_MODEL_FAMILY`
- `--model-head` / `GIGASTT_MODEL_HEAD`
- `--transcript-style` / `GIGASTT_TRANSCRIPT_STYLE`
- `--model-precision` / `GIGASTT_MODEL_PRECISION`
- `--v4-mkl-runtime-dir` / `GIGASTT_V4_MKL_RUNTIME_DIR`
- `--language-hint` / `GIGASTT_LANGUAGE_HINT` (Multilingual-v2 only)

See [docs/cli.md](docs/cli.md#explicit-v4-full-context-file-profile) and
[docs/multilingual-v2.md](docs/multilingual-v2.md). The [supplemental FP32
delivery guide](docs/v4-supplemental-delivery.md) documents explicit bounded
volume installations. Use `gigastt download --pack` with an explicit
`--destination` for the [signed RNNT bundle](docs/v4-rnnt-delivery.md#verify-and-install)
or the [signed supplemental bundles](docs/v4-supplemental-delivery.md#install-with-the-cli).
Default and lean v3 behavior is unchanged. Ordinary file inputs are bounded to
30 seconds and there is no implicit model fallback. Explicit raw v4 RNNT FP32
`transcribe` can opt in to the separate [GigaAM VAD](docs/v4-gigaam-vad.md)
sidecar with `--v4-gigaam-vad-model` / `GIGASTT_V4_GIGAAM_VAD_MODEL` (120-second
source cap, at most 30 seconds per recognized segment). `transcribe-batch` and
`watch` also accept this sidecar and reject `--delete-source` when it is set.
Use `--v4-file-vad-model` / `GIGASTT_V4_FILE_VAD_MODEL` to select the same
profile for the raw bilingual RNNT listener's file routes. The `serve`
command can separately provision the same-family and same-head
[native v4 WebSocket profile](docs/v4-native-websocket.md) or
[conditioned Multilingual-v2 streaming profile](docs/multilingual-v2.md#native-conditioned-streaming):

- `--v4-streaming-model-dir` / `GIGASTT_V4_STREAMING_MODEL_DIR`
- `--v4-streaming-future-context-ms` / `GIGASTT_V4_STREAMING_FUTURE_CONTEXT_MS`

Native WebSocket clients must explicitly offer `gigastt-native-v4`; the
legacy v3 dialect retains its existing version and semantics. Bilingual native
v4 remains 1.4; conditioned Multilingual-v2 advertises 1.5 and accepts a typed
per-connection `language_hint` (reconnect to change it).
