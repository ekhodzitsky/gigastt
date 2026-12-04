# G.711 cumulative decode crossover diagnostic

This private experiment uses exactly the v2.23.0 ancestor and v2.24.0 main
candidate from the failed cumulative job. Its output does not replace or
reclassify the failed release gate. Do not add this overlay to the product
branch or report protected statuses from it.

## Prerequisites and stop conditions

One manual standard Ubuntu 26.04 x64 job with its own 60-minute deadline.
Use Rust 1.100.1 commit 20ddd0171 and protoc 3.21.12. Record the actual
runner image revision. The historical job used image 20261129.15.1.
A current 26.04 image is admissible only if both historical ELFs reproduce
and the current ELF interpreter and all dynamically loaded file hashes match
across arms before and after measurements. The corresponding historical
runtime file digests are unavailable. Fetch the two pinned
commits and run the overlay script with a new output path. Do not run
models, competing benchmark jobs on the same runner, arbitrary retries or
home-machine measurements. The original report archive contains executable
identities and Cargo provenance, not executable payloads. Rebuild both
detached revisions using the exact historical all-benchmark release command,
separate canonical target directories and locked dependencies. No timing
unless the two historical decode ELF digests match exactly. A source or
native-build mismatch is an identity blocker, with no adjusted or substitute
ELF measurements under this protocol.

Preflight verifies the Git trees, lockfiles and all decode benchmark fixture
hashes. The auxiliary executable compiles only after both original decode
ELFs have been verified. It produces the bit pattern of each full public PCM
output for A-law WAV, mu-law WAV and raw PCMU. Require identical finite PCM
outputs on the two revisions. Preserve partial output and stop on identity,
unit, negative-control or resource failures without repeating a run.

## Fixed comparisons

Keep the existing decode Criterion executable, fixture and benchmark
function. Select one unchanged case per fresh process with the existing
Criterion pilot flags (10 samples, one-second warmup, one-second measurement).
Measure PCM16 WAV first as a negative control, then exact A-law WAV, mu-law
WAV and raw PCMU. Pin one available logical CPU for every timed process.
For each case run eight pairs each of base/base, base/candidate and
candidate/candidate, with four forward and four reverse starts in each
series and a fixed rotated/interleaved control order. Draw no conclusion
from a case whose same-binary null range leaves ±5%. PCM16 must also stay
within ±5% for A/B. Both positive and negative directions use the ratio
candidate/base irrespective of execution position. Keep each raw sample in the runner workspace through analysis. Preserve only
allowlisted 10-value numeric iteration/time arrays, process means, ratios,
arm order, image and hashed closure in
job logs, with no decoded PCM, binaries, local paths or full raw artifacts.
Record start/end CPU accounting and load. Do not exclude outliers. The four
public comparisons require at least 384 seconds at the configured warmup
and sample time, before process overhead, builds and the optional phase tests.
Each Criterion process has a 60-second cap and each phase process 15 seconds,
all under the single 60-minute job deadline.

Classify the public case as reproduced only if every A/B process-mean ratio
is above 1.05 with both same-binary controls stable. Classify as within-limit
on this runner only if every A/B ratio is at most 1.05 and controls are stable.
Crossings or invalid controls are inconclusive. The range is an empirical
stability and diagnosis criterion. It does not assert independent process
measurements or substitute the protected Criterion confidence interval.

When at least one public case reproduces, compare three diagnostic phases over
the same mu-law content with the same pair/control procedure. The first phase
uses the public raw route at 16 kHz to isolate decode and pass-through. Fresh
resampler runs the exact public cached resampler at 8→16 kHz with no previous
filter state for each 24,000-sample input, excluding clone preparation.
Cached resampler repeats with allocated output and a warmed filter. These
measurements can support a fresh-construction/allocation or hot-processing
hypothesis if the corresponding phase shifts while other phases remain stable.
They cannot identify a package, operation or product fix on their own. Stop
with an incomplete phase result at the first unstable same-binary control.
Do not instrument the historical executable or alter product code.
