# Performance and dependency acceptance

A dependency update that changes an inference backend, model, frontend, codec,
thread policy or enabled Cargo features is a product behavior change. A matching
API, successful compilation, passing unit tests, or unchanged speaker labels
are insufficient evidence that it is safe to ship.

Before accepting such a change, identify the affected workloads and compare the
base revision with the candidate using the same assets, hardware, release
profile, thread/pool settings and options. Record cold load time, warm latency
and throughput, peak memory, quality and failures. Check concurrent requests
when pools or threads change. Include the dependency/feature delta and its
transitive build and distribution costs in the review. Unmeasured changes to a
runtime backend must not be merged as routine dependency maintenance.

Keep model and corpus checksums, code revisions, raw measurements, warmup and
aggregation rules with the results. A measured regression needs a fix before
release; do not remove a gate, widen a threshold, or replace the baseline just
to turn the checks green. New benchmarks need a comparable base measurement;
missing, renamed and removed benchmark results require investigation.

## Automated checks

- **Release Model** rebuilds both RNN-T heads from verified FP32 packaging
  sources and compares the pinned previous and candidate INT8 bundles on
  seven frozen long-form recordings. Aggregate WER, per-file phrase deletions,
  cold/warm latency, peak RSS and encoder size must pass before publication.
  The explicitly approved memory/size trade-off for the exact ConvInteger to
  float-Conv transition is recorded by model hash, not a blanket relaxation.
  See [the quantization protocol](rnnt-quantization.md).

- **Benchmarks (regression gate)** runs in every manually dispatched CI.
  Each group measures the immutable ancestor and candidate on one runner
  with locked dependencies. The decode shard checks both case inventories
  and runs each pair consecutively on one Linux CPU. All ordinary Criterion
  cases retain the 5% lower confidence bound limit. Missing or invalid comparisons,
  changed executable identities and failed builds/runs fail the gate.
  Tokenizer decode (64 and 1024 synthetic IDs) uses an independently qualified
  same-process arithmetic paired comparison instead. The workflow chooses
  this method before measurements; there is no fallback after a failed
  control or comparison. See [the paired tokenizer method](#required-tokenizer-comparison)
  below.
- **Speaker performance** downloads and verifies the 26 MB WeSpeaker model.
  Its release-mode test exercises real Golos speech prefixes of 0.5, 1.5 and
  3 seconds, short inputs, silence, concurrent pool users, offline turns and
  streaming feeds/finalization. Embeddings must match both the CPU oracle and
  frozen vectors (maximum component error below 0.001). Seven alternating
  timing rounds must have median candidate/oracle ratio at most 1.20.
  It also builds the same test-only production-path probe in clean base and
  candidate checkouts, each with its own locked dependencies. Seven alternating
  pairs of separate Linux processes must preserve embeddings and offline/streaming
  turns. Median paired increases above 20% for load, embedding, offline or streaming
  time, or above 10% for RSS/peak RSS, fail the check. This catches changes shared
  by the live oracle and candidate, including an ONNX Runtime upgrade.
- **ASR performance** requires both `rnnt` and `e2e_rnnt` from the same
  run, attempt, compiler and revisions. Each head compares both binaries on
  one worker using pinned INT8 models and fixtures. Missing evidence, unreviewed
  transcript changes and resource or latency regressions fail the gate.
- **Model smoke** requires all three Linux performance gates and the combined
  macOS job. Candle/Metal builds, lints and tests run after ANE measurements.
  Model smoke runs and fails when a dependency fails. This is
  necessary because a skipped required GitHub job can otherwise permit merge.
  Keep `Model smoke` required in branch protection.
- **Quality Gate (WER/RTF/RSS)** continues to exercise the bundled recognition
  fixtures in full manual CI (`full=true`). A release requires this gate as well as the checks
  above, Format, Clippy and Unit Tests to succeed.

The release validator checks the latest `ci.yml` main run (manual, or a historical push run) for the exact
release commit, including its latest attempt and named jobs. A successful run
for another SHA, an earlier green run followed by failure, or missing/skipped
jobs cannot authorize publication. GitHub binary/Docker releases and requested
npm/PyPI publication use this validator. Manually run full main CI and wait for it before tagging;
if CI is still pending, the release fails safely and can be rerun after success.
Direct manual publication remains an operator responsibility; run the same
validator before `cargo publish` or any publication outside these workflows.

## Required tokenizer comparison

CI splits decode, mel, resample, transcript and tokenizer across five hosts.
Four groups cover seven targets. Transcript runs snapshot and checks CTC beam
startup on both revisions (real logits remain opt-in). The fifth builds both
tokenizer libraries under one time and disk budget. Only main saves compiler objects.
ASR, speaker and benchmark pairs build concurrently in separate detached
checkouts with independent Cargo targets. Both builds finish before timing.
Each pair runs sequentially on one host. The pilot keeps its single-host
comparison and legacy shadow. The tokenizer step
adds the same test-only C ABI wrapper to each owned revision checkout,
builds each library using its own existing role target, verifies exactly
which independently built libraries are mapped in one process and restores
the temporary source overlay. The wrapper executes the existing deterministic
synthetic tokenizer workload, checks output bytes and exact decode counts,
and keeps Rust ownership inside each library.

The benchmark job pins Rust 1.100.1 and explicitly selects that toolchain
for both role builds. A future compiler change requires requalification of
the paired method. Other CI jobs keep their existing toolchain selection.

For both 64 and 1024 IDs, both order directions and both wall and thread
CPU time, 144 globally interleaved blocks per cell (72 ABBA and 72 BAAB)
feed the fixed arithmetic ratio-of-means and paired block bootstrap. These
produce 95% confidence intervals. The actual candidate lower confidence
bound above +5% in either direction fails. Reverse ratios are inverted to
candidate/base coordinates. Both same-pointer and distinct-copy identical
library controls require the entire interval within ±5%. Known additional
real decode-work controls at +8.333% and +25% must have lower bounds above
+5%; the +3.125% control must have its whole interval above zero and at or
below +5%. Missing, malformed, nonfinite, misidentified or incomplete
measurements, an invalid control or a resource/build failure fail closed.

The default `performance-gates criterion-shard` validates local executables,
the exact assigned cases and the paired tokenizer controls on their hosts.
The aggregate requires every group from one run and attempt, matching compiler
identities and exact revisions. Rerun the whole matrix after a shard failure.
The pilot retains `performance-gates criterion-paired` and all shadow checks
for the exact base and candidate. Raw measurements, provenance and
qualification controls are retained in separate CI artifacts. Reports retain
wall durations for the measurement child and the first raw recomputation, plus
descriptive cycle dispersion, lag-one correlation, and four successive
quarter ratios per cell. Those diagnostics do not change decisions or exclude
observations. The paired stage retains its 20-minute cap and the benchmark job
its 60-minute cap.

The driver allocates rows before warmup and writes them after the timed series.
The live checker requires the 144-block v2 report. Analyze archived 48-block
v1 reports offline with the original revision's estimator. These cannot
qualify a current run. The historical `criterion` checker can replay unpaired
Criterion reports. Its old
tokenizer primary/reverse/same-binary results are not an alternative route
to pass the new gate. The opt-in measurement pilot also retains historical
tokenizer shadow results in a separate directory, never mixed into or used
to override the mandatory comparison. A new comparison failure is not by
itself proof of a source-code regression, and this method makes no claim
about exclusive physical-host timing or other benchmark workloads.

## Manual CI operation

All workflows use `workflow_dispatch` only. Pushing branches or tags, opening or
editing a PR, a timer, or finishing another workflow never starts Actions.
Local checks and required GitHub status checks remain in place. Push first;
start the checks deliberately when the revision is ready to review.

In **Actions → CI → Run workflow**, select the PR branch and enter the full
40-character SHA of its accepted ancestor as `baseline_sha`. The resolver rejects
moving refs, missing commits, unrelated history and comparison against the
candidate itself. Use the last accepted revision covering the entire change;
do not replace a failing baseline with the candidate to hide a regression.
The default `full=false` runs the branch checks, including all three Linux performance gates
and Model smoke. It does not run full E2E, E2E coverage, the ORT CoreML execution-provider
smoke or all Docker builds. These expensive checks are opt-in with `full=true`.
The ANE bridge comparison below runs in ordinary manual CI when its code or
Objective-C dependencies change.

The Feature Powerset job keeps a reviewed canonical inventory as its
coverage contract. Platform providers and the `candle`, `__internals` and
`ort-load-dynamic` axes are excluded from the enumerated combinations:
dedicated jobs or explicit minimal checks cover them. A narrow alias proof
may remove redundant requests for the reviewed `unlace` and `extended-aac`
labels, not the real `file-decode` or `legacy-webm-opus` features. The job
compares effective classes and dependency-tree witnesses, checks alias
declarations and source observers, and compiles alias and dedicated
witnesses explicitly. A failed proof runs the original full matrix;
compilation failures remain fatal; it is not a general equivalence analyzer.

The compiler checks run as three independent native Cargo Hack partitions.
Each checks the selected native inventory before compiling and records the
actual ordered commands of its successful child process. The final Feature
Powerset job requires all three same-attempt receipts, identical inventory,
toolchain and alias-proof mode, exact nonoverlapping coverage, and the alias
and dedicated-feature witnesses once when the proof succeeds. Otherwise the
original full inventory is partitioned, with no alias omissions. A mixed
proof result, compiler failure, cancelled or missing partition, or
incompatible receipt fails the aggregate. If retrying a feature partition is
necessary, rerun all feature partitions in the same attempt; previous-attempt
receipts are not accepted. The standalone unpartitioned script remains
available for local full-matrix checks.

Each ASR head, speaker and each benchmark group require separate physical evidence.
Only edits to existing guides in the [reviewed list](../scripts/ci/identity-tools/src/git.rs)
can reuse results. Each group checks its own CPU, software, revision and
measurement history. Missing or ambiguous evidence triggers fresh measurements.
Any other change, full run, container qualification or pilot forces measurement.

Reuse searches at most eight accepted first-parent merges for an exact
physical receipt for the requested performance role. The current main merge
and each visited anchor must have the exact tested second-parent tree and a
successful latest, unambiguous CI run/attempt with successful Model smoke.
The candidate and each intervening accepted tested branch crossed toward
an older anchor must have linear history from its accepted base, bounded
to 32 commits; every transition is checked
against the reviewed modified-path allowlist. A changed input stops the
search at that boundary, even when a later commit reverts it. A changed
identity policy or workflow always requires fresh physical measurements.
The proof checks software, native tools, compiler, runner image and visible
hardware identity, locked build inputs, and verified pinned model and ORT
inputs. The small receipt is recorded only after successful physical checks.
A known inherited role is not a physical anchor: no receipt is read for that
role. Search may continue after a complete physical receipt differs only in
CPU fingerprint; the selected older physical receipt must still match every
software and hardware identity field exactly. Other mismatches, missing or
expired evidence, ambiguous or failed runs, and malformed proofs invoke the
original comparison. The API search shares a 90-second deadline; exceeding
the bound also requires physical measurements.
The performance setup actions are pinned to the reviewed commits, except
the existing Rust cache action tag. Its actual bounded runner-extracted
source tree is hashed in both the physical receipt and the identity check;
a changed or unavailable action source requires physical measurements.

Reuse carries forward an earlier result with its original provenance and
noise limitations. Recognition smoke, ANE and all protected checks still run.

### Observed CI optimization results

The [distributed rollout](https://github.com/ekhodzitsky/gigastt/actions/runs/49235794344)
took 27m 05s. The [first run recording all six identities](https://github.com/ekhodzitsky/gigastt/actions/runs/49246549176)
took 23m 14s including queues. Its tokenizer job took 12m 36s and ASR took
14m 15s. Runner placement and cache state varied. To verify reuse, inspect
each identity step and its original run ID before citing a result.
Only a physical comparison produces a new performance receipt.

Two successful ordinary manual CI runs provide a descriptive comparison.
The first used the full 2,625-command feature inventory and separate candidate
speaker check builds; the second verified 873 effective feature classes plus
five explicit alias witnesses and reused the candidate speaker executable.

| Hosted job | [Before (PR 583)](https://github.com/ekhodzitsky/gigastt/actions/runs/47916197113) | [After (PR 584)](https://github.com/ekhodzitsky/gigastt/actions/runs/48029828926) |
| --- | ---: | ---: |
| Feature Powerset | 121m 24s | 30m 00s |
| Speaker performance | 33m 55s | 16m 38s |
| Benchmarks (regression gate) | 37m 14s | 30m 24s |
| ASR performance | 30m 37s | 30m 47s |
| Dispatch to workflow completion | 121m 29s | 31m 41s |

All three physical comparisons in PR 584 produced identity receipts. These
hosted timings are descriptive and runner conditions vary between runs.
In [PR 592](https://github.com/ekhodzitsky/gigastt/actions/runs/49118205457),
the 153-command inventory (417 canonical) with dedicated feature checks took
3m 56s, 5m 21s and 6m 05s across three parallel shards. Including queue time,
the feature aggregate passed 14m 48s after dispatch. This measures the feature
jobs only. The table above predates the change in combination coverage.

A subsequent [documentation-only run (PR 585)](https://github.com/ekhodzitsky/gigastt/actions/runs/48037523650)
under the original direct-baseline identity policy reused the accepted
Criterion result (34 seconds for the job, rather than another physical
comparison). Speaker and ASR receipts differed only in the CPU fingerprint,
so those roles performed their physical checks successfully. This is an
observed role-specific reuse result, not a claim that every runner will match.

The [bounded role-anchor policy bootstrap (PR 586)](https://github.com/ekhodzitsky/gigastt/actions/runs/48058060567)
then ran all three physical comparisons and recorded their receipts because
the identity policy had changed. The successful job durations were 30m 35s
for Criterion, 23m 51s for Speaker and 27m 00s for ASR; Feature Powerset
completed in 38m 33s. No comparison reused an older anchor in this bootstrap.
The run establishes physical evidence for the new policy, not a measured
older-anchor reuse result.

The remaining ordinary physical critical path is roughly half an hour.
Identity reuse can avoid repeated physical comparisons only for the narrow
reviewed changes and matching evidence described above. Missing, expired
or mismatched receipts, changes to the workflow itself, or unknown software
and native inputs require the original physical checks. An inherited role
never provides a new physical measurement anchor.

For a PR from a fork, a maintainer may push its reviewed head to a temporary
branch in the destination repository and dispatch on that branch. The mirrored
commit must match the PR head exactly; do not merge or rebase it onto another
commit for validation. Publication hygiene verifies both that SHA and the PR
destination repository. This preserves the same checks for external contributors
without requiring write access to Actions in their fork.

Also run **Publication hygiene** on the same branch, providing `baseline_sha`
and `pull_request_number`. It verifies the PR's exact head before checking its
title, body, branch, commits and content. Wait for all protected checks before
merging. A new commit requires another manual run; old checks do not approve it.

GitHub does not count `workflow_dispatch` job checks toward PR protection. CI and
Publication hygiene therefore also report their actual job results through the
commit status API, with the same required names and GitHub Actions identity.
Statuses start as pending; only a successful corresponding job reports success.
Failure, cancellation, skipped or missing jobs report failure. Runs are serialized
per workflow and commit to prevent an older result from overwriting a newer one.
Keep the required checks and their GitHub Actions source restriction enabled.

Equivalent CLI commands (replace the branch, SHA and PR number):

```sh
gh workflow run ci.yml --ref your-branch -f baseline_sha=FULL_ANCESTOR_SHA
gh workflow run publication.yml --ref your-branch \
  -f baseline_sha=FULL_ANCESTOR_SHA -F pull_request_number=123
```

### Experimental measurement controls

Manual CI also accepts `measurement_pilot=true` to collect additional paired
measurements after the existing required comparisons. This is an opt-in
experiment, not an alternative way to pass a gate. A failure in a required
comparison remains a failure even when the experimental results look favorable.

The `criterion-pilot` artifact retains seven interleaved A/A (same executable)
and A/B pairs for two tokenizer and two audio decoding workloads, alternating
arm order. Each observation is a fresh process with a one-second warmup,
one-second measurement window and ten raw samples. The paired ratio range is
a conservative nominal median interval assuming independent pairs; independence
on a hosted runner is not established. An unstable control or an interval
crossing the 5% limit is not evidence of regression or equivalence. Workload
identities are embedded in the recorded executables; do not use this pilot to
qualify changed benchmark definitions or fixtures without comparing those inputs.

The `objc-cached-load-pilot` artifact separately records first and repeated
cached model loads for both requested compute policies, as well as key and
metadata work in fresh processes. Seven interleaved A/A and A/B pairs include
copied, content-identical A/A caches and executable and cache identities. The
original combined load, encoder output, inference and RSS checks are unchanged.
Neither experiment is qualified as an acceptance criterion until the hosted
controls establish adequate reproducibility and sensitivity.

After merging, explicitly run `ci.yml` on `main` with `full=true` and the accepted
pre-change ancestor SHA. The release validator checks the exact commit, the
latest completed run and successful required jobs; a quick run with skipped
quality checks cannot authorize publication. Historical successful push runs
remain valid evidence, but a newer failed manual run prevents reusing them.
Release, model publication, Homebrew, platform builds, soak, Miri, dependency
resolution and standalone benchmarks each require their own manual dispatch.
A successful Release does not automatically start Homebrew.

## Running the ASR check locally

The Linux CPU comparison uses Rust tooling and builds two immutable revisions
in release mode, each
with its own `Cargo.lock`. It installs the identical public-API probe as a
dedicated integration-test target in both clean source checkouts and compiles
that target alone using `--release --locked`. Local target paths include the
revision. Hosted comparisons reserve fresh role directories under runner temp
and verify the run, attempt and revision before accepting artifacts. Provision both pinned
model bundles, then compare against the accepted ancestor:

```sh
for head in rnnt e2e_rnnt; do
  cargo run --locked -p gigastt -- download --model-variant "$head" \
    --model-dir "$HOME/.gigastt/asr-performance-models/$head" --skip-diarization
done
cargo build --quiet --locked --manifest-path scripts/benchmarks/asr-tools/Cargo.toml --bin asr-performance && GIGASTT_ASR_MODELS="$HOME/.gigastt/asr-performance-models" \
  scripts/target/debug/asr-performance --base FULL_ANCESTOR_SHA
cargo test --locked --manifest-path scripts/benchmarks/asr-tools/Cargo.toml
```

The candidate defaults to `HEAD`; uncommitted production changes are not measured.
Use `--candidate SHA` to select another commit. A same-commit comparison is
permitted locally as a noise control; CI's baseline resolver rejects it.
`scripts/benchmarks/asr-tools/asr-performance-assets.json` pins every model and audio file by SHA-256.
Each head processes three bundled Golos clips and a deterministic 35.97-second
concatenation with silence gaps, exercising file windowing. No new corpus is
downloaded. Both binaries finish building before measurements start.

Seven alternating pairs of fresh processes use the CPU provider, one pool slot
and at most two encoder threads. Both binaries are pinned to the same first
one or two allowed logical CPUs; the probe verifies the actual affinity. This
prevents migration between fast and efficiency cores on hybrid hosts. It does
not reserve those CPUs against other applications. Each process measures model loading, its first
transcription, then warmed transcription of each file. Each file has an untimed
warmup; short clips then run ten times and report mean time per transcription
to reduce scheduling jitter on sub-100ms calls. The long file runs once after
its warmup. Every repetition must preserve its transcript and duration.
Median **paired** ratios
must be at most 1.20 for load and first transcription, and 1.10 for each warmed
file, RSS and peak RSS. No aggregate average may hide a slow individual case.
All texts must be nonempty and identical between repetitions. Between revisions,
exact equality is required except for a source-controlled, explicitly reviewed
pair of complete strings described below;
durations and configuration must match the pinned workload. Missing rounds,
failed subprocesses, malformed numbers or changed inputs fail the gate.
The tolerances account for measurement variability, not permission to ship a
known slowdown. A legitimate recognition change requires a reviewed quality
comparison, not silently disabling the text check.

Protocol 2 fingerprints `scripts/benchmarks/asr-tools/asr-reviewed-text.json` and records every
applied review in the report. A review matches only its exact accepted base
revision, assets-manifest checksum, head, file and complete before/after
strings. It cannot authorize another punctuation change, a different workload
or a different baseline. The review itself must preserve the sequence of
lexical tokens and numerals. Measured transcripts are never normalized to make
them pass. Both sides must still be individually stable across all seven
processes; mixing the old and new strings within one side fails. First-call
equality, all configuration/input checks and all numerical limits remain
unchanged.

The initial review covers only removal of the middle repetition's em dash and
following space in E2E `long.wav` against the pinned accepted revision. All 48
lexical tokens and their order are unchanged. It does not establish phrase
recovery or authorize other recognition changes. Protocol 1 reports retain
their original exact-equality rule: their recorded failures are not
retroactively accepted by adding a review. New measurements use protocol 2;
`--check` reports which exact reviews were applied without rewriting its input.

The physical comparison verifies the exact Cargo artifact, dedicated test
listing and single-test invocation, and checks executable and build-receipt
hashes before accepting measurements. Each job retains logs, commit IDs,
binary, probe and asset hashes and measurements in `target/asr-revisions/`.
For CI reports append `--head rnnt` or `--head e2e_rnnt` to the two-head command
`cargo run --quiet --locked --manifest-path scripts/benchmarks/asr-tools/Cargo.toml --bin asr-performance -- --check target/asr-revisions/report.json`.
Run without other CPU-intensive tasks. A failed rerun overwrites the old report
with incomplete evidence instead of leaving stale passing measurements.

This measures the file ASR engine, including decoding, features, encoder,
recognition decoder and window stitching. It excludes punctuation restoration,
ITN, diarization, HTTP overhead, WebSocket streaming, concurrent requests and
non-CPU providers. The long case repeats short speech; it does not establish
long-form recognition quality. Transcript equality on these fixtures is a
regression guard, not a replacement for corpus WER. The separate full quality
and speaker gates remain required. Linux RSS includes mapped model pages and
native libraries; it is not a portable physical-memory footprint. Load timings
use fresh graph caches but warm filesystem pages, not cold disk startup.
Changes affecting excluded workloads require additional representative evidence.

## Running the speaker check locally

Provision the default model directory with `gigastt download` (without
`--skip-diarization`). For a standalone oracle check, run:

```sh
cargo test -p gigastt-core --release --locked --lib \
  inference::diarization::model_tests::test_speaker_quality_and_latency_against_cpu_oracle \
  -- --ignored --exact --test-threads=1 --nocapture
cargo test --locked --manifest-path scripts/benchmarks/performance-tools/Cargo.toml
```

On Linux, run the mandatory comparison with an immutable base commit:

```sh
cargo run --quiet --locked --manifest-path scripts/benchmarks/revision-tools/Cargo.toml --bin compare-speaker-revisions -- --base <base-commit-sha> --candidate-model-checks
```

Both temporary checkouts build a fresh `speaker_revision` integration target
with the locked release profile. The overlay widens visibility for the private
speaker and runtime entry points only in these copies. It includes the original
model tests and golden vectors. The library uses production configuration,
so compare timings and RSS within a run. Unit jobs retain the full test suite.
CI checks the candidate oracle and both resource modes in separate processes
before the seven pairs. Each check verifies the listing, result and binary hash.
Without `--candidate-model-checks` only the paired comparison runs.

Both builds finish before timing. Logs include `speaker-performance.log`,
`speaker-resources-*.log` and `target/speaker-revisions/report.json`.
Embeddings use the same nine prefixes; offline and streaming timings include the
full pipeline on the concatenated clips with silence gaps. Each path is warmed
before timing. Model hashing warms the filesystem cache before measuring load.
All seven pairs must use matching assets, CPU counts and four speaker pool slots;
missing or invalid measurements fail. The same-source probe must compile against
both revisions; an incompatible test seam needs review, never a skipped comparison.

For an additional same-build diagnostic of the legacy backend:

```sh
for backend in production legacy-tract; do
  GIGASTT_SPEAKER_RESOURCE_BACKEND="$backend" cargo test -p gigastt-core \
    --release --locked --lib \
    inference::diarization::model_tests::test_speaker_resource_probe \
    -- --ignored --exact --test-threads=1 --nocapture
done
```

This measures the test process after nine three-second embeddings with four
pool slots. It includes the loaded native libraries, excludes the recognition
model and is not a full server memory measurement. Load time depends on the
filesystem cache; do not label a warm-cache process start as cold disk loading.

Missing or changed model assets fail the test. Do not run other CPU-heavy work
concurrently with timing. CI retains the speaker timings and Criterion reports.
The frozen vectors in
`crates/gigastt-core/src/inference/diarization/speaker-embeddings.f32le` contain
three consecutive 256-component little-endian f32 embeddings for the first
24,000 samples of `golos_00.wav`, `golos_01.wav`, and `golos_02.wav`. They were
computed with CPU ONNX Runtime (`ort` 2.0.0-rc.13), polyvoice 1.0's fbank/CMVN
frontend (byte-identical to 0.19 and 0.21), and the pinned WeSpeaker SHA-256
`3955447b0499dc9e0a4541a895df08b03c69098eba4e56c02b5603e9f7f4fcbb`.
Regenerating them requires an independently reviewed quality comparison.

## What these checks establish

The speaker oracle uses the pre-migration CPU budget (available CPUs divided
by four pool slots, at least one intra-op thread). Unset
`POLYVOICE_SESSION_POOL_SIZE` and `POLYVOICE_INTRA_THREADS` when running the
reference test; the production adapter continues to honor these existing
upstream tuning variables. Idle speaker workers do not spin while another
session or ASR inference uses the CPU.

The speaker oracle detects replacing the production CPU implementation with a
substantially slower backend, without depending on the speed of a particular
runner. The 20% allowance is for measurement variability; it is not permission
to introduce known slowdowns. Fixed vectors detect changes shared by the live
reference and candidate frontend. Offline and streaming comparisons preserve
the existing pipeline behavior on these fixtures.

These short clips are not a labeled meeting corpus and do not establish DER on
long meetings, overlap quality, all execution providers, or all CPU models.
Revision comparisons cover speaker latency and memory on these Linux fixtures;
they do not establish full-server peak memory with simultaneous ASR requests.
Changes affecting these areas require representative measurements in addition
to the automated gates. Timing tests cannot prove absence of every regression.

The Engine uses gigastt's CPU runtime for speaker inference. The historical
public `SpeakerEncoder` alias still names polyvoice's extractor, so its tract
feature remains for Rust source compatibility. Engine inference must not use
that alias; removing the public dependency surface belongs in a major release.

### Objective-C bridge updates

The manual CI ANE job compares the base and candidate when `objc2*` locked
dependencies or production Core ML bridge sources change.
`compare-objc-revisions` in `scripts/benchmarks/objc-tools` builds both revisions with the same release
probe and checksum-verified encoder package. Three speech fixtures must produce
identical encoder output shapes and hashes. Seven alternating paired process
runs measure cached model loading, inference and peak RSS; a median latency
regression above 5% or RSS increase above 10% fails the check. Cold compilation
is retained separately and excluded from the cached comparison. Raw logs and
measurements are uploaded as the `objc-revisions` artifact.

Both CPU-only and CPUAndNeuralEngine policies are exercised. The latter does
not establish that a hosted runner used physical ANE hardware. This bridge
check measures encoder equivalence, not end-to-end WER. Unaffected changes skip
the optimized ownership build, model download and comparison. The macOS job
feeds the required Model smoke status, so failure, cancellation or a skipped job
blocks merge. CI remains manually dispatched.

The pinned Core ML bridge comparison model uses the CoreML8 opset and requires
macOS 15 or newer. CI uses macOS 26 for CoreML and ANE. The comparison rejects an
older host before downloading assets or building either revision.
