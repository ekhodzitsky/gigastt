# Contributing

## Development

Use Rust 1.101 or newer, a native C/C++ toolchain, and `protoc`. On Debian or
Ubuntu, install the native prerequisites before running Cargo:

```sh
sudo apt-get install build-essential pkg-config protobuf-compiler libssl-dev
```

On macOS, install the Xcode command-line tools and `brew install protobuf`.
The default build downloads ONNX Runtime. Its locked build dependency chain
is `ort-sys` → `ureq` → `native-tls`; on Linux this requires OpenSSL development
headers and libraries through `openssl-sys`. This is a build prerequisite even
though the application's HTTP client uses Rustls. Inspect the active chain with
`cargo tree --workspace -i openssl-sys --edges normal,build`.

For a Linux OpenSSL installation outside the system search path, put the following
exports in your local shell setup, substituting the actual development prefix:

```sh
export OPENSSL_INCLUDE_DIR=/path/to/openssl/include
export OPENSSL_LIB_DIR=/path/to/openssl/lib
test -f "$OPENSSL_INCLUDE_DIR/openssl/opensslv.h"
```

Use `lib64` or the architecture-specific library directory when that is where
the installation keeps its libraries. An unpacked Debian development package
also keeps generated headers under `include/<multiarch>`; expose that directory
to the C compiler as well, for example on x86_64:

```sh
export CFLAGS="${CFLAGS:+$CFLAGS }-I$OPENSSL_INCLUDE_DIR/x86_64-linux-gnu"
```

Only add that flag when the directory exists. Both headers and link libraries
must come from a compatible OpenSSL installation. With system packages, leave
these overrides unset and let `pkg-config --cflags --libs openssl` discover them.
The same environment must be available to Git's pre-push hook. No temporary
helper script or dependency-feature change is required.

```sh
cargo build                            # CPU debug build
cargo build --features coreml          # macOS ARM64 with CoreML
cargo build --features cuda            # Linux x86_64 with CUDA 12+
cargo build --features ane             # macOS ARM64 native ANE (file and live)
cargo build --features candle          # experimental Candle/Metal
cargo build -p gigastt-ffi             # C-ABI FFI layer (Android / mobile)

cargo test --workspace --lib --bins    # unit tests (no model needed)
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all -- --check
```

During development, use [focused package and module tests](../docs/testing.md#focused-development-loop).
Push the completed local batch once for full model-free verification. See the
[local verification procedure](../docs/testing.md#full-model-free-merge-checks) for standalone checks and exact-tree rebases. The custom
WER benchmark runs model-free checks by default; explicit `--run` enables corpus
execution, and `--run --required` enables the bundled quality gate.

Enable the repository hooks once. Commit hooks check whitespace, public
content and messages. Pre-push checks publication metadata and runs the
[local batch checks](../scripts/check-local-batch.sh) on the clean candidate tree.

```sh
git config core.hooksPath .githooks
```

Keep internal planning in the ignored local backlog. Do not publish tracker
identifiers or private planning files in commits, branches, tags or PR text.
Run `cargo run --quiet --locked --manifest-path scripts/ci/publication-tools/Cargo.toml --bin check-publication --` to check the staged tree and branch;
CI also checks commit history introduced by the PR and its title/description.

For E2E, load/soak, model-backed and feature checks see [Testing](../docs/testing.md).
Run `cargo run --quiet --locked --manifest-path scripts/maintenance/docs-tools/Cargo.toml --` and `cargo test --locked --manifest-path scripts/maintenance/docs-tools/Cargo.toml`
when editing documentation. The drift gate includes crate/SDK/benchmark READMEs.

## Engineering rules

- **Rust style and size.** Apply [Rust development rules](../docs/rust-development.md)
  to new and changed code. The architecture check prevents new or growing
  violations. Apply 4-40-400-4000-40000, including tests and all targets.
  Existing debt can only shrink. Inherit the root workspace lints in every member.
- **Single responsibility and SOLID.** Give modules one clear responsibility
  and narrow contracts. Keep domain logic independent of HTTP, CLI, filesystem
  and inference backend details where possible. Direct dependencies toward
  those contracts and isolate backend-specific code in adapters. Preserve
  behavior when substituting implementations and test shared contracts across
  implementations. Introduce traits or separate crates when a concrete
  substitution, consumer or build-isolation benefit warrants them.
- **DRY and simplicity.** Give shared behavioral rules, constants and validation
  one owner. Reuse existing code and standard-library facilities before adding
  abstractions or dependencies. Keep independent test oracles independent of
  the implementation they check.
- **Safe Rust and explicit failures.** Use `#![forbid(unsafe_code)]` for
  pure application crates and modules. New `unsafe` is forbidden everywhere,
  including FFI, tests and macros. Keep existing native boundaries isolated.
  Each existing unsafe block needs a local `SAFETY` argument covering its ownership,
  lifetime and validity obligations. Document unsafe API caller obligations.
  Avoid blanket lint exceptions. Handle expected failures with `Result` or
  `Option`, use typed public errors and propagate errors with `?` and context.
  No `unwrap()` / `expect()` on production paths or silent error suppression.
  Preserve existing data on failed operations, bound resource use and define
  cancellation and partial-completion behavior.
- **Focused verification.** Write a failing regression test before fixing an
  existing behavior. During development run focused module or crate tests and
  relevant consumer contract tests when a public boundary changes. Use model-free
  fixtures where possible, including failure cases. For performance changes use
  focused existing microbenchmarks with equivalent inputs and a measured
  end-to-end workload to verify the user-visible effect. Follow the existing
  [performance policy](../docs/performance-regressions.md) for inference changes.
  The workspace tests and required merge checks described here still apply.

## Pull requests

- Group reviewed changes in one PR. Keep each change reversible in its own commit. Rebase on `main` before opening.
- CI and Publication hygiene must be dispatched manually on the exact PR head
  when validation is requested. Pushes do not start checks. Follow
  [manual CI operation](../docs/performance-regressions.md#manual-ci-operation);
  required statuses still need to pass before merge.
- `cargo deny check` passes (license + advisory + sources).
- For user-visible changes: add a bullet under the `## [Unreleased]` section of `CHANGELOG.md`.
- Use English [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/)
  for commits and PR titles. The format is `type(scope): description`, with an
  optional scope such as `core`, `server`, `cli` or `bench`. Keep subjects short
  and present-tense. Examples include `fix(cli): preserve conflicting inputs`,
  `perf(core): reuse mel feature buffers` and
  `refactor(server): isolate job event delivery`. Mark incompatible changes
  with `!` or a `BREAKING CHANGE:` footer describing the migration. Use a
  Conventional Commit PR title as the merge or squash commit subject.

## Dependency and runtime changes

Follow [performance and dependency acceptance](../docs/performance-regressions.md).
Backend, model, codec and thread-policy changes require measured quality, speed
and resource comparisons. Compilation and API compatibility do not establish
performance compatibility. Performance gates apply to automated dependency PRs
as well as hand-written changes.

## Release checklist

Release artifacts are produced by [`release.yml`](workflows/release.yml)
by manual dispatch with an existing release tag. Pushing the tag does not start
the workflow. Never upload tarballs manually — the workflow is the single
source of truth, and out-of-band uploads break SHA-pinned clients (e.g. Murmur).

1. **Bump version** in `Cargo.toml` (`version = "x.y.z"`). Run `cargo check` so `Cargo.lock` updates.
2. **Update `CHANGELOG.md`**: move the `## [Unreleased]` bullets into a new `## [x.y.z] - YYYY-MM-DD` section; leave an empty `## [Unreleased]` for the next cycle.
3. **Verify locally**: `cargo test --workspace --lib --bins && cargo clippy --workspace --all-targets -- -D warnings && cargo fmt --all -- --check && cargo run --quiet --locked --manifest-path scripts/maintenance/docs-tools/Cargo.toml --`.
4. **Merge through a PR**: commit the release preparation, merge after required checks pass, and explicitly dispatch full CI on the exact resulting main commit (`full=true`),
   with an accepted ancestor SHA. Wait for performance and quality gates to pass.
5. **Tag & push** (signed):
   ```sh
   git tag -s vx.y.z -m "gigastt vx.y.z"
   git push origin vx.y.z
   ```
6. **Dispatch Release** from the reviewed workflow revision, then wait for it:
   ```sh
   gh workflow run release.yml --ref main -f tag=vx.y.z
   ```
   It must produce:
   - `gigastt-x.y.z-aarch64-apple-darwin.tar.gz`
   - `gigastt-x.y.z-x86_64-unknown-linux-gnu.tar.gz`
   - `gigastt-x.y.z-aarch64-unknown-linux-gnu.tar.gz`
   - `gigastt-x.y.z-x86_64-pc-windows-msvc.tar.gz`
   - `SHA256SUMS.txt`
   - Per-asset `*.sha256` files

   The CUDA Linux *tarball* is still not built (the `linux-x86_64-cuda` matrix entry is
   commented out until the CUDA install path stabilizes), so CUDA users either take the
   published `ghcr.io/ekhodzitsky/gigastt:cuda` image or build from source.

   The same workflow also publishes multi-arch GHCR images (`:x.y.z` / `:latest`, plus
   `:x.y.z-cuda` / `:cuda`), offline bundles and `.deb` packages, an SBOM, SLSA provenance
   and optional minisign signatures when the signing secret is configured.
   Dispatch `homebrew.yml` separately to propose a Formula update PR, then
   manually run its checks and review it; see
   [Homebrew release updates](../docs/homebrew-release.md).
7. **Verify the release page** on GitHub — all assets attached, release notes generated.
8. **Publish to crates.io** (only after step 7, from the validated release commit).
   Run `GITHUB_REPOSITORY=ekhodzitsky/gigastt cargo run --quiet --locked --manifest-path scripts/benchmarks/performance-tools/Cargo.toml --bin performance-gates -- release "$(git rev-parse HEAD)"`
   with authenticated `gh` before publishing:

   ```sh
   cargo publish -p gigastt-quantize --dry-run
   cargo publish -p gigastt-quantize
   cargo publish -p gigastt-core --dry-run
   cargo publish -p gigastt-core
   cargo publish -p gigastt --dry-run
   cargo publish -p gigastt
   ```
   Publish unpublished workspace dependencies in order: `gigastt-quantize`,
   `gigastt-core`, then `gigastt`. Skip versions already published; verify their
   identity instead of attempting to overwrite them. `gigastt-ffi` is a cdylib and not published to crates.io.
   The dry-run must succeed before the real publish. A failed `cargo publish` after the tag is pushed means the tag and crate diverge — fix forward with `vx.y.z+1`; do NOT re-tag.
9. **Language bindings ship separately**, each via `workflow_dispatch`: `node-prebuilds.yml`
   (npm), `python-wheels.yml` (PyPI), `ios-xcframework.yml`, `android-aar.yml`. They are not
   triggered by the tag — run them when a release needs to reach those ecosystems.
10. **Announce** briefly (GitHub release body already covers it; no separate post required).

### If the release workflow fails

- Re-run failed jobs via the GitHub UI. Do not re-tag.
- If the tarball layout needs a fix, land the patch on `main`, bump to `vx.y.z+1`, and re-tag. The old tag stays as-is (immutable history).

### Never

- `--no-verify` on commits, `--no-gpg-sign` on tags.
- Manual `gh release upload` of binary assets — breaks downstream SHA pinning.
- Hand-editing published release assets.
