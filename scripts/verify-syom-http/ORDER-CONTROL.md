# Same-binary HTTP order diagnostic

This branch is intentionally diagnostic-only. Do not merge it. The earlier
mixed-load failure remains valid and unchanged. Neither a passing original
gate nor a reproduced A/A order effect qualifies a Syom candidate.

The prior hosted baseline executable, exact source, lockfile, compiler,
static ORT, model and input hashes must match before any ASR. Both A1 and A2
run the same executable from one release build. Preserve the previous runner
build directory name for reproducibility.

Run independent FFmpeg geometry and the original independent-reference ASR
profile, then the original serial canary shape with A/A equality instead of
the inapplicable candidate-vs-FFmpeg quality gate. Both roles must agree and
match the independently established native baseline duration geometry using
the existing sample bound. The numeric canary limits remain unchanged.

Keep the original quiet preflights, four warmups per load server and the
seven original waves, 32 public cases per wave per role. The original burst,
fault and 12 load gate functions are imported without source edits. Run the
original queue/cancel/watchdog profiles. Exactly one standard hosted attempt:
failure does not trigger a retry.

Absolute sequence uses monotonic seconds relative to the load phase, with
each role's elapsed time since its last warmup or burst. Capture cumulative
CPU, PSI, process and cgroup deltas outside bursts; no extra HTTP probes.
Existing info-level encoder/greedy stage logs are summarized after the timed
bursts, if available. No logging-level changes. The queue observer records
times/statuses/client code categories of existing calls, the initial busy
observation and later available observation. Actual slot release is only
interval-censored, not a precise observed event. No extra polling traffic.

A descriptive reproduction requires second-arm p95 and p99 service latency
to exceed first-arm latency in all seven waves, like the previous result.
Separately report excursions reaching the original ratio limit. A reproduced
effect is evidence of an order/carryover confound, not proof of its physical
cause or proof that the different binaries are equivalent. A negative result
also cannot establish candidate correctness.

Only allowlisted aggregates, relative times, public revision/hash
identities, known status/code categories and gate outcomes leave the runner.
Do not publish PCM, text, response bodies, logs, raw paths, credentials or job
IDs. The old qualification evidence and scripts remain untouched.
