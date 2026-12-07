# Prospective balanced HTTP latency protocol

This source-only prospective protocol does not reinterpret any historical
failure. The earlier paired A/B and same-byte A/A results remain valid
negative results. The historical percentile estimator, 1.5 ratio, RSS
ratio/absolute allowance and 64 MiB steady growth limit are unchanged.
The prospective population is larger and order-balanced, not the old
32-request per-wave decision rule. The old 32-request block ratios remain
in the evidence as descriptive controls, never retroactive acceptance.

## Fixed inputs and budget

Use the already pinned exact current baseline and candidate release
executables, source, compiler, static ORT, signed model, 32 ordered public
cases, FFmpeg presentation and human-reference checks. The original
serial canary must pass first; both same-byte roles use the individually
verified baseline reference. No changed product source, retry rule or
response qualification. Bind all original identities before and after
every cohort. Standard hosted job, first attempt only. Original quiet
preflight before each cohort, no optional repetitions.

For each existing wave 1, 2, 4, 8, 8, 8, 8, run four fixed paired blocks,
each exactly the original 32 requests per role. First-role patterns are
ABBA/BAAB, alternating across waves (two first positions per role every
wave). Maintain both independently initialized, cache-isolated servers
resident for that cohort with identical original pool and encoder options.
Each role receives four initial warmups, then four untimed warmup
requests immediately before each of its own measured blocks, readiness
recovery and a fixed one-second idle interval. This replaces the prior
unequal immediately-repeated/long-idle carryover. Record the actual
observed order and idle interval, PSI and raw CPU counters outside
measured requests.

Exactly 128 responses per role per wave, 896 per role per complete
cohort. All observed final service timings and complete client timings
including retries enter the same historical percentile function, without
trimming; p95 index121 and p99 index126 in the 128-value sorted array.
Preserve all original 32-block operands and ratios. Every pooled wave
and each of four latency metrics must satisfy candidate <= baseline *
1.5. Use the exact operand comparison, not rounded-display ratios.
Memory comparison remains sampled peak RSS <= baseline * 1.25 + 32 MiB;
steady increase <= 64 MiB across every one of the 16 c=8 block-end
observations, anchored at the first. All responses must match their
qualified references and every arm must exercise upload admission.

Cohorts, fixed order:

1. A/A full seven-wave control: both roles execute the identical pinned
   baseline file. All eight existing nonfault gates and clean shutdown
   must pass; in addition all latency ratios and peak memory inequality
   must pass in the reverse direction.
2. Positive live HTTP latency sensitivity: same-byte A/A, one c=1 wave
   of four 32-request pairs, both test paths through identical owned
   loopback forwarding endpoints. A2 holds the complete real backend
   response for a monotonic one-second interval before emission, A1
   emits without a configured delay. All 128 emitted responses per role
   must remain correct, clean shutdown and peak memory gate pass; the
   measured minimum A2 delay must be at least one second and all four
   latency ratios strictly exceed the unchanged 1.5 limit. This tests
   live end-to-end HTTP measurement sensitivity, NOT a slower ASR core
   or product executable. No synthetic edits to measured timestamps.
3. A/B full seven-wave candidate cohort only if 1 and 2 pass. All eight
   nonfault gates and clean shutdown required. The four independently
   exercised deterministic fault gates are separate prerequisites for
   the overall 12-gate qualification; this module never qualifies a
   complete release.

Maximum 3840 measured response observations (1792 + 256 + 1792) plus
480 per-block warmups and 24 initial warmups, and the unchanged upstream
canary. The known-delay control does not delay warmups. Failed controls,
unexpected technical errors or negative candidate stop the protocol;
no extra samples, repeats, post-output interpretation or fallback.
The parent standard hosted workflow should impose a bounded measurement
step (25 minutes) and a finite full job budget. Timeout is negative or
inconclusive, never acceptance. No new run by this module.

## Integration and evidence

Call `run_measurement(args,cases,expected,out,cpus,observe)` only after
the original independent reference and serial canary pass. It uses
the existing argument object, case order, preflight, actual Server,
burst, readiness and percentile functions unchanged. The output
directory must not exist. Import module alongside the exact pinned
historical qualification modules. The returned sanitized summary and
the separately validated four fault gates require independent
reconciliation. Even on eight-gate pass, `qualified` remains false.
Only allowlisted `measurement-summary.json` leaves the hosted temporary
tree, with digests of private observations, numeric operands, counts,
rank witnesses, preflights and relative order. Do not publish raw
responses, transcripts, paths, logs, audio, model or source artifacts.

Model-free tests include exact pooled percentile rank, fixed order
and budget, malformed/tampered/reordered observations, A/A reverse
direction, exact numeric and steady-memory boundary, genuinely delayed
loopback response, failed-control stop and negative-candidate retention.
