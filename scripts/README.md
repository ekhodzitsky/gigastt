# Engineering tools

Rust is the default for standalone operational tools. Each package has a
locked dependency graph, an independent test suite and the same source policy.

| Package | Responsibility |
| --- | --- |
| [rust-policy](rust-policy/) | Architecture limits and existing debt |
| [release-tools](release-tools/) | Release refs, status reporting, checksums and Homebrew/Swift pins |
| [publication-tools](publication-tools/) | Git publication and PR metadata validation |
| [docs-tools](docs-tools/) | Documentation drift and relative links |
| [check-tools](check-tools/) | Runtime isolation, Android, release, WER and model baseline validation |
| [model-tools](model-tools/) | Verified model installation, frontend extraction, inventory and bundle preparation |
| [model-pack-tools](model-pack-tools/) | Deterministic signed v4 archive/volume packaging and verification |
| [notice-tools](notice-tools/) | Third-party notice staging and archive checks |
| [feature-tools](feature-tools/) | Cargo feature proof and shard receipts |
| [performance-tools](performance-tools/) | Performance and release acceptance |
| [identity-tools](identity-tools/) | Fail-closed physical performance identity receipts |
| [tokenizer-tools](tokenizer-tools/) | Qualified paired tokenizer measurement and receipt validation |
| [ci-tests](ci-tests/) | CI workflow and native prerequisite contracts |
| [quality-tools](quality-tools/) | Pinned long-form and short-form model quality |
| [benchmark/gates](../benchmark/gates/) | Dual-constraint, sidecar and resampling evidence gates |
| [benchmark/tools](../benchmark/tools/) | Edge and dual-constraint measurement harnesses, WER analysis and G.711 oracle |

Run a named executable with Cargo:

```sh
cargo run --locked --manifest-path scripts/check-tools/Cargo.toml --bin check-wer-summary -- --self-test
```

Python files still present here are tracked migration inputs, not preferred
implementations for new tools. Research-only Python lives under
[benchmark/research](../benchmark/research/). See the
[review and inventory](../docs/python-maintenance.md) for migration criteria.
