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
  guide, and mutate records through the CLI. Planning does not start development.
  Group independently reviewed tasks in one bounded PR. Keep one reversible
  commit per change. Read the local pipeline before selecting or delegating work.
  Prefer the smallest verifiable user benefit. A supported decision to leave
  the code unchanged is a valid result. Scale review depth to risk.
- Keep internal planning identifiers and local tool state out of tracked files,
  branches, commits, tags and PR metadata. Describe what changed and why in English.
- Use the installed `rust-skills` instructions when writing, reviewing or
  refactoring Rust. Local skill installations are optional checkout tooling;
  load only relevant rules.
- Follow [Engineering rules](.github/CONTRIBUTING.md#engineering-rules) for
  module design, safety and verification, and
  [Pull requests](.github/CONTRIBUTING.md#pull-requests) for commit conventions.
- Apply [Rust development rules](docs/rust-development.md) before editing Rust;
  keep new code within the architecture gate and use the local build-cache policy.
- Engineering tools use Rust; retain Python only for reviewed ML/research or
  foreign-language consumer needs in [the Python inventory](docs/python-maintenance.md).
- Commit verified changes with English Conventional Commits and push the review
  branch; do not merge or publish before required checks pass.
- Never bypass Git hooks or weaken required checks to publish a change.

## Build artifacts

- Check free space before large builds or benchmarks. Reuse the main
  workspace's `target/` for routine builds and keep incremental builds enabled.
- For disposable worktrees, probes and external consumers, use a dedicated
  `CARGO_TARGET_DIR` per concurrent job and `CARGO_INCREMENTAL=0` for one-off
  builds. Exclude build directories from backups.
- After checks, preserve required binaries, lockfiles, flags, hashes and
  results outside the disposable directory. Remove only build directories
  you created for that task. Keep models, fixtures and research intact.
- Never clean during builds, tests, profiling or benchmarks. When idle,
  preview reusable cache cleanup with `cargo sweep --time 14 --dry-run .`
  and follow the [local cache policy](docs/rust-development.md#fast-local-builds).

## Build and validation

Rust 2024, Rust 1.101 or newer. Use the pinned [toolchain](rust-toolchain.toml).
Native build dependencies and OpenSSL setup are in
[Contributing](.github/CONTRIBUTING.md#development). Default builds fetch ONNX
Runtime at build time; offline inference does not imply an offline build.

```sh
git config core.hooksPath .githooks
cargo fmt --all --check
bash scripts/check-rust-tools.sh
cargo test --workspace --lib --bins
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy-production
cargo run --quiet --locked --manifest-path scripts/maintenance/docs-tools/Cargo.toml --
cargo run --quiet --locked --manifest-path scripts/ci/publication-tools/Cargo.toml --bin check-publication --
```

Accumulate reversible commits locally on one short-lived branch. Run the full
workspace tests and Clippy once per completed batch through the pre-push hook.
Remove merged branches and reserve tags for versions and published assets.
The custom WER target runs only model-free checks by default. Corpus execution requires
explicit `--run`; use `--run --required` for the bundled quality gate.
Use explicit integration targets. Model-backed, load/soak, long-form and feature
checks are documented in [testing](docs/testing.md).

All GitHub workflows use manual `workflow_dispatch`; do not add automatic push,
PR, schedule or chained triggers. Dispatch only when requested. Required checks
still apply to merging and publishing; see
[manual CI operation](docs/performance-regressions.md#manual-ci-operation).

## Local code graph

Use `graphify update .` at a batch boundary to refresh the local AST graph
without an API key. Inspect `graphify-out/GRAPH_REPORT.md`, then use
`graphify explain`, `graphify affected` or `graphify path` to locate callers.
Verify inferred edges and apparent cycles in source. After intentional
deletions, use `graphify update . --force` to accept a smaller graph.
Generated files stay local. Graphify is optional and runs outside CI.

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

- Write efficient Rust that a Python or JavaScript developer can follow.
  Add complexity only for correctness or a measured benefit. No new `unsafe`,
  including tests, macros and FFI. Reduce existing debt when possible.
- Apply 4-40-400-4000-40000. Count self among four arguments, allow 40 lines
  per function, 400 per file, 4,000 per Cargo package and 40,000 across the
  repository. Count tests, build scripts, examples, benches and tools.
  Existing excess may only shrink. Keep one package per real responsibility.
  Keep tests in separate files.
- Inherit workspace lints in every product manifest. The source gate limits
  panic paths and explicit discards per file across feature combinations.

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
- Streaming endpoint, CTC confirmation and experimental file options are
  documented in [CLI](docs/cli.md), [CTC confirmation](docs/stream-ctc-confirmation.md)
  and [long recordings](docs/long-recordings.md). Preserve their opt-in defaults.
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


For optional inference profiles and wire-version constraints, consult
[speaker attribution](docs/speaker-attribution.md),
[v4 full-context CLI](docs/cli.md#explicit-v4-full-context-file-profile),
[v4 RNNT delivery](docs/v4-rnnt-delivery.md),
[supplemental delivery](docs/v4-supplemental-delivery.md),
[v4 GigaAM VAD](docs/v4-gigaam-vad.md),
[native WebSocket](docs/v4-native-websocket.md) and
[Multilingual-v2](docs/multilingual-v2.md).
