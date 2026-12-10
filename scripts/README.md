# Engineering tools

Rust is the default for standalone operational tools. Each package has a
locked dependency graph, an independent test suite and the same source policy.

| Package | Responsibility |
| --- | --- |
| [rust-policy](rust-policy/) | Architecture limits and existing debt |
| [release-tools](release-tools/) | Release refs, status reporting, checksums and Homebrew pins |
| [publication-tools](publication-tools/) | Git publication and PR metadata validation |
| [docs-tools](docs-tools/) | Documentation drift and relative links |
| [check-tools](check-tools/) | Android, release, WER and model baseline validation |
| [model-tools](model-tools/) | Verified model installation, inventory and bundle preparation |
| [notice-tools](notice-tools/) | Third-party notice staging and archive checks |
| [feature-tools](feature-tools/) | Cargo feature proof and shard receipts |
| [performance-tools](performance-tools/) | Performance and release acceptance |
| [ci-tests](ci-tests/) | CI workflow and native prerequisite contracts |
| [benchmark/gates](../benchmark/gates/) | Dual-constraint and sidecar evidence gates |

Run a named executable with Cargo:

```sh
cargo run --locked --manifest-path scripts/check-tools/Cargo.toml --bin check-wer-summary -- --self-test
```

Python files still present here are tracked migration inputs, not preferred
implementations for new tools. Research-only Python lives under
[benchmark/research](../benchmark/research/). See the
[review and inventory](../docs/python-maintenance.md) for migration criteria.
