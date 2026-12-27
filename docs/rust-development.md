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
- Prefer ordinary structs, enums, owned values, references at inputs, and
  straightforward loops, conditionals and match expressions. Use iterator
  chains only when clearer. Use generics, explicit lifetimes, trait objects,
  async and macros when they solve a concrete problem.
- Before adding an abstraction, identify the concrete duplication, invariant
  or boundary it addresses. Remove forwarding helpers that add no behavior
  or compatibility value. Name a real caller for each new public API.
- Reserve Cargo features for differences in compiled code or dependencies.
  Prefer runtime settings for context, decoding and other choices that the
  same binary can support. Explain the build and test cost of a new feature.
- Validate external data at the boundary. Keep domain rules, orchestration,
  I/O and backend adapters separate. Preserve existing API and wire contracts.
- Return Result or Option for expected failures; add context at operation
  boundaries. Never unwrap or expect fallible production inputs. Tests may
  use assertions, unwrap and expect.
- Never add `unsafe`, including in FFI, macros, tests, benchmarks and tools.
  Keep legacy native operations isolated behind documented safe interfaces.
  Prefer a safe API or redesign the boundary when adding functionality.

- Use Rust for independent project tooling. Python is restricted to concrete
  ML, data, and binding interoperability needs; see [Python scope](python-maintenance.md).

## 4-40-400 and crate size

| Metric | Maximum for new code |
| --- | ---: |
| Function physical lines | 40 |
| Arguments, including self | 4 |
| Maintained Rust file physical lines | 400 |
| Crate implementation lines | 8,000 |
| All maintained Rust files combined, including tests and tools | 172,000 |
| Immediate tracked entries per `scripts/` or `benchmark/` directory | 20 |
| Markdown document physical lines | 200 |

Keep functions within four arguments including `self` and 40 physical lines.
Keep each Rust file within 400 physical lines, including separate test files.
Aim for 4,000–8,000 implementation lines per crate. Smaller crates are fine.
Split by responsibility. Existing excess is recorded in the debt baseline.

The repository ceiling counts every physical line of maintained `.rs` files,
including blank lines, comments, tests, examples and benchmarks. It has no
baseline exceptions. After adoption each batch inherits the lower of 172,000
and the physical Rust line count at its common ancestor with `origin/main`
(or the accepted comparison base in CI). Each merged reduction lowers the next
budget automatically. Work toward 100,000–120,000 lines by deleting redundant
logic and consolidating equivalent implementations. Preserve test coverage,
recognition quality, latency, throughput and memory budgets. Verify affected
workloads against the accepted revision before retaining a reduction.
Use meaningful Rust names and avoid opaque boolean flags. Do not create an
argument bundle solely to pass the limit. Preserve performance-sensitive
interfaces and required ABI signatures when reviewing existing exceptions.

Start substantial modules with module documentation, and document meaningful
public APIs with rustdoc (units, contracts, invariants, failure conditions).
Comments explain why, not what. Update architecture and API references when
behavior changes. The append-only changelog is exempt from the Markdown limit.

## Streaming state and packet cost

Design new streaming paths so that, for equal input and context, the engine's
work per packet and retained session state are independent of the length of
the published transcript. Keep only the history needed for future inference.
Avoid decoding committed tokens again. Bound pending audio and unfinished
words, including speech without boundaries. Define the error and recovery
behavior at the limit. Never silently discard speech.

Measure engine deltas separately from transport snapshots. Preserve existing
wire contracts and document known exceptions such as
[legacy audio retention](stream-retention.md). For sustained real-time claims,
replay one hour at input pace and compare minutes 1, 30 and 60. Record retained
bytes, RSS, p95 packet processing time and backlog. Check that compute RTF
stays below one and that history causes no sustained growth. Report startup
peak separately from steady memory.

## Testing and enforcement

Keep tests in separate files (tests.rs, tests/ or integration test files);
production modules only declare test modules. Test behavior, invariants,
failure paths and regressions. Do not weaken checks or acceptance baselines.
Follow the existing [performance policy](performance-regressions.md) for
inference changes.

### Choosing evidence

1. **Fast checks** use small model-free fixtures. In failure regressions,
   assert the specific error variant or wire code and the resulting state.
   Compare a valid retry after a rejected packet with a fresh control. For a
   failure that invalidates the stream, verify that no successful final escapes
   and that reset restores fresh-session behavior.
2. **Model checks** exercise the affected inference path explicitly. Match
   model identity, PCM, packet schedule, style and precision. Use independent
   expected values for changed stages. Matching text cannot waive a failed
   numerical check. Record the first divergence before changing expectations.
3. **Acceptance** evaluates human-labelled speech, reliability, latency and
   resources separately under the linked performance policy. Count transport
   failures separately from lexical errors. For live output distinguish first
   token, visible draft, committed word and Stop-to-Final latency.

For an explicitly requested model or benchmark run, declare the expected
case IDs, require a nonempty selection and compare actual IDs with that set.
Report expected, executed, skipped and failed counts. Fail the requested check
on missing required assets, missing, duplicate or unexpected cases, skips,
unexpected fallback or failures. A successful Cargo filter with zero matches
provides no evidence. Optional fixtures may remain ignored in ordinary
model-free runs. These are review criteria even when a runner only prints
a warning. See [test commands and fixture requirements](testing.md).

### From baseline to acceptance

- **Baseline.** Record reproducible results for a correct implementation,
  including failures and limitations. A slow baseline is useful evidence.
- **Optimization.** Profile first. Change one factor at a time and alternate
  base and candidate on the same host. Use smoke cases for quick feedback,
  known regressions for protection and development data for tuning.
- **Acceptance.** Freeze the candidate, scoring rules and thresholds before
  using the holdout. Data used for tuning becomes development data. Use a fresh
  holdout for the next independent claim. Report noisy or incomplete comparisons
  as inconclusive and keep existing release gates intact.

### Required checks

Run from the repository root:

```sh
cargo fmt --all --check
cargo test --locked --workspace --lib --bins
cargo clippy --locked --workspace --all-targets -- -D warnings
bash scripts/check-rust-tools.sh
```

The architecture checker parses Rust syntax independently of inference builds
and checks maintained Rust files, function spans, argument counts, inline
tests and Markdown size. It totals physical Rust lines under each package's
`src/`, including binary targets and excluding separate tests (`tests/`,
`tests.rs`, `*_tests.rs` and `proptests.rs`). Inline tests count until moved.
It fingerprints explicit `unsafe` constructs in maintained Rust source by
file, token content and occurrence count, before macro expansion. Never add
an unsafe allowance. Remove entries as legacy constructs disappear.
Existing violations are
recorded in scripts/maintenance/rust-policy/baseline.tsv: they may remain or shrink, not
grow. Reduced or resolved violations require reducing or removing baseline rows;
do not regenerate the baseline to make a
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
