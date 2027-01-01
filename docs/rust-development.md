# Rust development rules

Write simple, efficient Rust as if the reader were a JavaScript or Python
developer. Prefer correctness and clear ownership over demonstrating language
knowledge. Keep hot paths efficient; introduce complexity only for a measured
performance benefit or a concrete correctness requirement.

Rust 1.101 supports per-function optimization hints. Use `#[optimize(speed)]`
or `#[optimize(size)]` only with a measured benefit for the relevant profile.
Compare the same workload and verify output equivalence before retaining a hint.

## Code and architecture

- Prefer KISS, SOLID, DRY and YAGNI: small responsibilities, one owner for
  each rule, and no speculative extension points.
- Review the whole call path. Remove helpers that only forward arguments
  unless they preserve a contract or isolate a boundary. Keep new items private
  until a caller needs wider visibility.
- Justify new dependencies against the build and maintenance cost of the
  alternatives. Use runtime settings for behavior within one build. Reserve
  Cargo features for changes to compiled code or dependencies.
- Prefer ordinary structs, enums, owned values, references at inputs, and
  straightforward loops, conditionals and match expressions. Use iterator
  chains only when clearer. Use generics, explicit lifetimes, trait objects,
  async and macros when they solve a concrete problem.
- Validate external data at the boundary. Keep domain rules, orchestration,
  I/O and backend adapters separate. Preserve existing API and wire contracts.
- Return `Result` or `Option` for expected failures. Add context at operation
  boundaries. Keep `unwrap()` and `expect()` out of new code. Tests may
  return `Result` and use assertions to verify outcomes.
- Handle failures where they affect the outcome. If an operation is best
  effort, explain locally why ignoring its failure is safe. Scope lint
  exceptions to the smallest affected item and supply `reason = "..."`.
  Each root workspace member must set `[lints]` with `workspace = true`.
  Rust denies unused must-use values and implicit unsafe operations in unsafe
  functions. Clippy denies unexplained allowances, `dbg!`, `todo!` and
  `unimplemented!`. Run the source gate alongside Clippy.
- Never add `unsafe`, including in FFI, macros, tests, benchmarks and tools.
  Keep legacy native operations isolated behind documented safe interfaces.
  Prefer a safe API or redesign the boundary when adding functionality.

- Use Rust for independent project tooling. Python is restricted to concrete
  ML, data, and binding interoperability needs; see [Python scope](python-maintenance.md).

## Session state and streaming costs

Give each session or job one owner for state transitions and resource release.
Keep the data needed to enforce a transition with the code that performs it.
Define which errors permit further input and when cancellation releases a slot.

Keep per-packet work and scratch space independent of previously published
audio and text. Account separately for any history a response contract requires.
Check input sizes before allocating, reuse buffers and review hot paths for
repeated parsing or copying. Compare early and late packets in the same long
stream when a change could make latency or memory grow with duration.

## 4-40-400-4000-40000

| Metric | Maximum for new code |
| --- | ---: |
| Function physical lines | 40 |
| Arguments, including self | 4 |
| Maintained Rust file physical lines | 400 |
| Physical Rust lines per Cargo package, all targets | 4,000 |
| All maintained Rust files combined, including tests and tools | 40,000 |
| Immediate tracked entries per `scripts/` or `benchmark/` directory | 20 |
| Markdown document physical lines | 200 |

Keep functions within four arguments including `self` and 40 physical lines.
Keep each Rust file within 400 physical lines, including separate test files.
Count every physical line, including comments and blanks. Assign each Rust
file to its nearest Cargo package. Include build scripts, tests, examples,
benchmarks and tools. Files outside packages still count toward the total.
Split packages at real ownership boundaries.

Existing excess is recorded in the debt baseline. While above 40,000, the
repository must also stay at or below the count at the merge base with
`origin/main` or the CI comparison base. A checkout without a default base
still enforces the saved limits. Preserve test coverage,
recognition quality, latency, throughput and memory budgets. Verify affected
workloads against the accepted revision before retaining a reduction.
Use meaningful Rust names and avoid opaque boolean flags. Do not create an
argument bundle solely to pass the limit. Preserve performance-sensitive
interfaces and required ABI signatures when reviewing existing exceptions.

Start substantial modules with module documentation, and document meaningful
public APIs with rustdoc (units, contracts, invariants, failure conditions).
Comments explain why, not what. Update architecture and API references when
behavior changes. The append-only changelog is exempt from the Markdown limit.

## Testing and enforcement

Keep tests in separate files (tests.rs, tests/ or integration test files);
production modules only declare test modules. Test behavior, invariants,
failure paths and regressions. Do not weaken checks or acceptance baselines.
Follow the existing [performance policy](performance-regressions.md) for
inference changes.

For recovery regressions, assert the specific failure and the resulting state.
Check the next request can acquire released resources. When sessions share a
pool, verify that a failing session leaves concurrent work intact. Derive
expected results independently of the implementation under test.

For explicitly requested model or benchmark runs, verify the expected case IDs
and report expected, executed, skipped and failed counts. Treat an empty
selection, missing inputs or skipped required cases as incomplete verification.

Run from the repository root:

```sh
cargo fmt --all --check
cargo test --locked --workspace --lib --bins
cargo clippy --locked --workspace --all-targets -- -D warnings
bash scripts/check-rust-tools.sh
```

The architecture checker parses Rust syntax independently of inference builds
and checks function signatures, inline tests and Markdown size. The previous
8,000-line implementation check also
remains active during migration so removing tests cannot mask production growth.
Under `crates/`, it counts direct `unwrap`, `unwrap_err`, `expect`, `expect_err`,
`panic!`, `unreachable!` and `let _ =` forms per file, including tests, macro
bodies and inactive feature branches. This token check includes discards of
values without a must-use annotation. It cannot infer types or inspect macro
expansions. Reductions must lower the corresponding count.

Run `cargo clippy-production` for all workspace libraries, binaries and build
scripts with default features. It denies unwrap, expect, panic and unreachable
calls, wildcard discards of must-use values and undocumented unsafe blocks.
Document native memory ownership and layout requirements at each operation.
The checked tensor constructor retains its documented assertion on invalid
shapes. Both the local batch and CI require the production check alongside
the all-target workspace check.

Use `cargo clippy-strict` to audit the full target policy with compiler type
information. It reports existing violations as errors, including tests and
native boundaries. The normal workspace Clippy gate and source checks must
pass throughout migration. Keep new workspace packages under `crates/`.

The source gate fingerprints explicit `unsafe` constructs in maintained Rust source by
file, token content and occurrence count, before macro expansion. Never add
an unsafe allowance. Remove entries as legacy constructs disappear.
Existing violations appear in `scripts/maintenance/rust-policy/baseline.tsv`.
They may remain or shrink and must never
grow. Reduce or remove the corresponding baseline rows when fixing violations.
Do not regenerate the baseline to make a
change pass. Existing ABI exceptions require explicit review. The checker
enforces the stricter size limits without weakening existing workspace
Clippy warnings; the policy tool itself also uses the strict Clippy thresholds.

## Fast local builds

Use dev/test profiles for normal iteration; debug symbols are disabled but
incremental compilation, overflow checks and debug assertions remain enabled.
Release and wheel profiles retain their existing behavior. Override debug
symbols locally when debugging requires them.

Use `cargo check --locked --workspace --all-targets` for intermediate checks.
Optional local sccache can share dependency compilation across projects; keep
incremental builds enabled, use a local disk cache, and do not hardcode a
machine-specific wrapper in this repository. Inspect `sccache --show-stats`.

Do not fully clean target after each build. With no active builds, inspect
old artifacts using `cargo sweep --time 14 --dry-run .` and then run without
the dry-run flag when appropriate. Set a local size budget suited to the
workspace and native build dependencies, not the small resume generator.
Use full cargo clean only for damaged caches or major tooling changes.
Never clean models, fixtures or evidence as Cargo artifacts.

For dependency changes use `cargo tree --locked -e features`,
`cargo tree --locked -d` and optionally `cargo machete`. Prefer minimal
features; measure slow builds with `cargo build --locked --timings` before
adding tools, profiles or dependencies.


## Dependency source pins

Candle 0.11.1 and its matching neural-network and Metal crates use the released
registry packages. UniFFI's build-time Askama template generator temporarily
uses [upstream PR 771](https://github.com/askama-rs/askama/pull/771), pinned by
full commit in Cargo.toml and Cargo.lock, until a published version includes
the maintained TOML parser. No third-party source copies are needed in this
repository. Only the official Askama Git source is allowed by cargo-deny;
remove that explicit allowance and the patch together after the registry fix.
