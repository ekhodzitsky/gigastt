# Engineering tools

Rust is the default for standalone operational tools. The `scripts/` packages
share this directory's `Cargo.lock` and `target/`; benchmark packages use the
corresponding files under `benchmark/`. Executables and test suites retain
their existing boundaries. The `notice-tools` package keeps its own lockfile
and target directory because production Dockerfiles copy only that package.

| Package | Responsibility |
| --- | --- |
| [rust-policy](rust-policy/) | Architecture limits and existing debt |
| [release-tools](release-tools/) | Release refs, status reporting, checksums and Homebrew/Swift pins |
| [publication-tools](publication-tools/) | Git publication and PR metadata validation |
| [docs-tools](docs-tools/) | Documentation drift and relative links |
| [check-tools](check-tools/) | Runtime isolation, lifecycle, Android, release, WER and model baseline validation |
| [model-tools](model-tools/) | Verified model installation, frontend extraction, inventory and bundle preparation |
| [model-pack-tools](model-pack-tools/) | Deterministic signed v4 archive/volume packaging and verification |
| [notice-tools](notice-tools/) | Third-party notice staging and archive checks |
| [feature-tools](feature-tools/) | Cargo feature proof and shard receipts |
| [performance-tools](performance-tools/) | Performance and release acceptance |
| [identity-tools](identity-tools/) | Fail-closed physical performance identity receipts |
| [tokenizer-tools](tokenizer-tools/) | Qualified paired tokenizer measurement and receipt validation |
| [ci-tests](ci-tests/) | CI workflow and native prerequisite contracts |
| [quality-tools](quality-tools/) | Pinned long-form and short-form model quality and diagnostics |
| [asr-tools](asr-tools/) | Pinned full ASR comparison |
| [revision-tools](revision-tools/) | Isolated benchmark and speaker revision builds |
| [objc-tools](objc-tools/) | Native Objective-C revision and cached-load qualification |
| [criterion-pilot-tools](criterion-pilot-tools/) | Paired Criterion pilot diagnostics |
| [cache-tools](cache-tools/) | Read-only Cargo cache inventory |
| [container-tools](container-tools/) | Offline v4 MKL and REST/WebSocket qualification |
| [small-pack-tools](small-pack-tools/) | Standalone small multilingual archive and smoke checks |
| [benchmark/gates](../benchmark/gates/) | Dual-constraint, sidecar and resampling evidence gates |
| [benchmark/tools](../benchmark/tools/) | Edge and dual-constraint measurement harnesses, WER analysis and independent audio fixture tools |

Run a named executable with Cargo:

```sh
cargo run --locked --manifest-path scripts/check-tools/Cargo.toml --bin check-wer-summary -- --self-test
```

Operational engineering tools have no Python implementation in this directory.
Research-only Python lives under
[benchmark/research](../benchmark/research/). See the
[review and inventory](../docs/python-maintenance.md) for migration criteria.
