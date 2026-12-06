# Prospective grouped Syom 0.10.3 AAC qualification

This is a new qualification, not an exact replay of the historical 0.10.1
campaign. The old failed 495/202 ms result remains intact. All 15 source
WAVs and human references retain historical identity, but the 17 short
encoded derivative hashes differ. The 180 s fault M4A was exactly recovered.
No result from this harness may redefine earlier acceptance criteria. This
revision is the prospectively authorized independent source-geometry and
FFmpeg correctness protocol, with every old numeric resource/load gate
unchanged. The previous 31/32 paired correctness result (HE1 baseline
duration) and 27/29 historical PCM parity result remain negative; they are
not reclassified by a new result. No historical HTTP outcome is imported.

## Frozen inputs and build identity

Sealed bundle: http-manifest.json, inputs/human-manifest.json, 15 WAV,
15 deterministic LC M4A, two independently encoded HE ADTS, and
inputs/load-180s.m4a. It must match the constants inside
qualification_contract.py; all files are read and hashed, not merely manifest
fields. No generated audio or private raw evidence should be published.

Both binaries must be independently built from immutable source commits,
with distinct Cargo targets and identical Rust compiler and release profile.
Baseline commit is 648122b47ffc5cb29c142c621b8619bd66174357.
Grouped candidate commit is 60358a2fdbc6b8ae9958af18bf227f0ed4b1b6f4.
Verify both source HEADs, trees, lock hashes, and absence of tracked changes
from separate source checkouts throughout the campaign. Use pinned Rust
1.98.1 (exact full `rustc -vV` identity in the contract). The source witness
also hashes the exact Rubato/Symphonia implementation files from the actual
Cargo registry directory used by the build; do not substitute other versions.
Baseline default features vs candidate default+extended-aac, Linux x86-64.
Pass actual release binary SHA256s and a separately hashed attestation generated
from actual compilation/link records. Example structure (placeholders are not
valid evidence):

    {
      "baseline": {
        "source_commit": "648122b47ffc5cb29c142c621b8619bd66174357",
        "source_tree": "0a98d6e5dd5451e53258bb4ea030bb9bf4768034",
        "cargo_lock_sha256": "082686628545335df42d8d6d3c2fb689ca4026a5915b6db75bf7058d7bafd61b",
        "binary_sha256": "<64 hexadecimal chars>",
        "ort_archive_sha256": "184360cecb39400bc59f98269ed179f4925bf75dd11be084604f4070edbf1493",
        "rustc": "<identical full rustc -vV output>",
        "profile": "release",
        "target": "x86_64-unknown-linux-gnu",
        "features": ["default"]
      },
      "candidate": {
        "source_commit": "60358a2fdbc6b8ae9958af18bf227f0ed4b1b6f4",
        "source_tree": "a4af8d87dc4fbccfb7e56435f2dff597002786cb",
        "cargo_lock_sha256": "47433482232d1c63beab90298fcab34a3adf8ce06f61668ccb82344bec8a8826",
        "binary_sha256": "<64 hexadecimal chars>",
        "ort_archive_sha256": "184360cecb39400bc59f98269ed179f4925bf75dd11be084604f4070edbf1493",
        "rustc": "<identical full rustc -vV output>",
        "profile": "release",
        "target": "x86_64-unknown-linux-gnu",
        "features": ["default", "extended-aac"]
      }
    }

The harness validates consistency of these attestations, not whether a caller
actually compiled and linked with those inputs. Preserve real cargo/ORT link
attestations; never infer linked runtime identity only from an archive path.
Current static CPU-only ORT 1.31.0 archive differs from historical ORT.
The model directory must contain the four pinned built-in RNNT INT8 files and
no custom manifest / FP32 encoder. FFmpeg and ffprobe are exact 7.0.2-static
tools pinned in the contract. All inference is on CPU, offline, no punctuation
or ITN, loopback only, owned processes with clean exit checks.

## Usage

First run the offline tests:

    python3 -m unittest -v test_qualification.py test_baseline_he_witness.py

With exact independently built executables/artifact paths and validated
attestation, invoke one mode in a NEW output directory:

    python3 qualify.py \
      --mode correctness \
      --baseline "$BASE_BIN" --baseline-sha256 "$BASE_SHA" \
      --candidate "$CAND_BIN" --candidate-sha256 "$CAND_SHA" \
      --baseline-source "$BASE_SOURCE" --candidate-source "$CANDIDATE_SOURCE" \
      --registry-source "$CARGO_REGISTRY_SOURCE" \
      --model-dir "$MODELS" --ort "$ORT_ARCHIVE" \
      --ffmpeg "$PINNED_FFMPEG" --ffprobe "$PINNED_FFPROBE" \
      --fixture-dir "$SEALED_FIXTURES" \
      --build-attestation "$ATTESTATION" \
      --build-attestation-sha256 "$ATTESTATION_SHA" \
      --out "$NEW_RESULT_DIR"

The local correctness mode does not run the concurrent load/fault campaign
or certify performance, even when all observed numeric canary ratios happen
to pass. A future standard Linux GitHub runner uses --mode hosted --cpus 0-3
if these are the actual four predeclared logical CPUs. Record runner image,
topology, link/build logs, CPU placement and disk availability. The script
requires GitHub Actions and four logical CPUs; visible virtual topology does
not establish exclusive physical cores. It records all reported SMT siblings,
and the same affinity is inherited by every server. Do not treat a quiet
standard hosted runner as isolated hardware.

Prospective hosted execution runs fresh independent oracle ASR and canary,
numeric canary thresholds and one bounded full load/fault schedule. It
cannot import local correctness results as hosted qualification. Before each
timed phase, at most three ten-second ambient checks require every observed
logical CPU below 10% busy and CPU PSI avg10 below 1; otherwise no timed phase
executes. Records retain all attempts. No process interruption,
host reconfiguration or repeat-to-pass. The previous historical failed
campaign remains negative regardless of outcome.

## Independent correctness admission (before performance)

- WAV source samples and human references are pinned.
- M4A exact presentation is proven by strict independent MP4 clock parsing
  and source sample counts, including fractional movie clock rounding.
  FFprobe's movie duration is cross-checked. FFmpeg full f32 decode and
  sample-exact atrim decode must agree on the exact prefix. The canonical
  presentation WAV is independently decoded again and must preserve all PCM
  bytes. The old untrimmed baseline can report either independent presentation
  duration or the independently proven full coded-frame extent (predeclared),
  not arbitrary new duration; candidate must report exact presentation within
  the original one-16k-sample tolerance.
- HE ADTS has no MP4 edit list. For the two sealed HE controls only,
  `baseline_he_witness.py` independently verifies exact decoder/resampler
  source identities, scans strict LC-core ADTS envelopes and derives the
  native 24 kHz Symphonia-to-Rubato output sample count. Baseline HE duration
  must match this derived core extent, with the original one-16k-sample
  bound. There is no alternative match against the candidate or FFmpeg
  presentation length. Candidate and independent oracle still must match full
  FFmpeg-decoded presentation PCM sample count within the same one-sample
  bound, cross-checked against the ADTS source packet geometry and 48 kHz
  SBR presentation rate. No bitrate duration estimate or historical response
  duration participates in this comparator.
- Baseline recognizes the canonical independent PCM WAV, never through its
  AAC decoder or through the candidate. Every candidate encoded result must
  equal this normalized oracle; WAV and HE text must stay identical between
  backends. A changed M4A transcript must strictly reduce human-reference edit
  error and retain all previously correct human-token positions, and match the
  independent oracle. Equal/alignment-improved error without independently
  retained correct tokens is not admitted.
- Both malformed controls (garbage and final 32-byte truncation, unchanged
  historical transformation) must yield matching 4xx; all positives must
  return 200, nonempty text, health and clean exit.
- Original canary p95/p99 ratio <=1.5 and peak RSS <=1.25 +32 MiB apply
  without change to hosted mode.

Only hashed normalized response text and human error counts go into summaries.
Raw PCM and server logs are private. For a failed gate, retain all results and
do not loosen the gate after seeing output.

## Original load contract

The independently admitted canary produces per-backend exact expected hashes
and duration; input/binary/model/runtime hashes are checked again before and
after load. The original burst and fault functions are retained in
load_engine.py, from original_load.py. Only imports and the
additional serial-canary profile differ; load/fault bodies and request schedule
are unchanged. The 7 alternating AB/BA waves contain 32 cases each, concurrency
1,2,4,8,8,8,8 (224 responses per arm), with 4 untimed short warmups. Two pool
slots, two encoder threads each, upload admission and retries retained.
Then both queue/cancel and watchdog profiles; 6 load/fault owned servers total.
The exact 12 original acceptance checks:
- responses and <=64 MiB steady growth separately for both backends (4);
- every per-wave service p95/p99 and client p95/p99 <=1.5x (2);
- observed upload admission (upload_busy) exercised per backend (1);
- candidate sampled peak RSS <=1.25x baseline +32 MiB (1);
- queue/cancel and watchdog/fault gates per backend (4), including timeout
  counters, recovery, 10 post-fault probes, and shutdown.
The result also requires clean exit of all six owned servers.

## Model-free implementation evidence

32 deterministic unit tests cover strict ADTS core geometry,
source pin validation, one-sample boundaries for both HE paths, immutable binding, exact gate count/schedule,
response tampering, quantile boundaries, peak/steady RSS and fault failures,
oracle/duration admission, previously correct negation loss, finite PCM and
CPU selection syntax. Actual sealed source byte checks and all 32 geometry
oracles passed in the model-free implementation witness, including exact
source proof of 66217/66900 baseline HE core frames and independent FFmpeg
presentation frames 66219/66901. No historical acceptance result is changed;
this HTTP harness checks duration and recognized text against the independent
PCM oracle, not direct candidate PCM bitwise identity. The separate native PCM
correctness work remains distinct. No ASR requests, hosted CI, source repository
edits or performance results are claimed by these model-free checks.

## Hosted wrapper and public provenance

This diagnostic branch substitutes the manual soak workflow only. Never merge
that workflow. The application revisions and package locks are pinned in
`attest.py`. The FDK fixture encoder is built separately from its public
version 2.0.3 source tarball and the MIT-licensed Syom adapter at commit
`2be19a2abbaea2261f82819d5e90bba5b8d28ed9`. This is not an application
dependency. The FDK binary may differ across compilers; all encoded fixture
bytes must reproduce the frozen hashes before either application build.
The unmodified load/fault bodies and the historical MP4 clock and I/O helpers
derive from Syom's MIT-licensed public consumer lab scripts.

The hosted wrapper uploads only model-free fixture admission, build/link
attestation, and aggregate gate evidence. It uploads no generated audio,
raw PCM, server logs, per-request texts, or arbitrary error objects. The
original raw runner results remain in the ephemeral runner during the job;
the aggregate report includes their SHA-256 identifiers and all computed
gate results. It cannot import an old result to bypass fresh admission.
