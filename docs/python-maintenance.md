# Python scope and maintenance

Rust is the product language and the default for independent engineering
tools. Keep Python only when it provides a concrete interoperability or
research benefit that Rust would not provide as simply.

## Decision rule

| Category | Default |
| --- | --- |
| Release, packaging, CI checks | Rust |
| Model manifests, checksums, verified downloads | Rust |
| Standalone performance gates and process orchestration | Rust |
| ML model conversion/training and third-party ASR comparison | Python where required |
| Corpus preparation and scoring coupled to Python ML/dataset tooling | Python when preserving the research pipeline is simpler |
| Python native-binding smoke tests | Python, as an independent consumer |
| Frozen research evidence | Preserve exact historical source and raw evidence |
| Simple command composition | Shell, not a new Python program |

For any new Python file, document the dependency or interoperability reason.
The architecture checker rejects unreviewed and stale inventory paths. New
research Python must be outside the engineering scripts directory.
Do not introduce Python for conventional filesystem or JSON automation.
A subprocess bridge to an existing research module is transitional, not a
reason to create a second implementation of a gate.

## Inventory and layout

[Python inventory](python-inventory.tsv) records every Python source present
at the start of the maintenance review: 211 files, 34,687 lines, including
tests. Of those, 105 independent engineering files were identified for
migration and 106 research/client files for retention. The status column
distinguishes completed ports from remaining migration work. The verified ports replace 68 Python sources and tests; the other 37 independent
engineering files remain migration inputs until equivalent native tools pass.
Embedded Python snippets in CI have also been replaced by native tools or
short shell composition.

- `scripts/` contains operational tools, organized as focused Rust packages
  and the remaining engineering migration inputs.
- `benchmark/research/` contains model/data preparation, Python-native
  framework adapters and multilingual research analysis.
- `benchmark/` retains the cross-engine harness, its runner packages, datasets,
  fixtures, and immutable historical result data.
- `crates/gigastt-ffi/tests/` retains independent native Python ABI coverage.

Do not delete a previous implementation until its Rust replacement preserves
the command contract, failure handling, pinned hashes, and regression tests.
Do not rewrite archived result identities when source files move; recover the
historical tool from the recorded source revision to reproduce old evidence.
Do not reduce the benchmark suite or weaken any acceptance threshold to make
a port pass.
