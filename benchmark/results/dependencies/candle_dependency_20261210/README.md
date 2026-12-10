# Candle dependency update — 2026-12-10 local comparison

Matched Candle FP32 RNN-T file recognition on an Apple Silicon MacBookPro18,3
with 16 GiB RAM, comparing the former local 0.11.0 patch with registry 0.11.1.
The candidate also uses serde 1.0.230; the exact source-input and Cargo.lock
hashes, model/audio hashes, binary identities and options are in
[paired.json](paired.json).

| Measurement | Median paired candidate/base change |
| --- | ---: |
| Cold process readiness | +4.50% |
| Warm latency, Golos 02 | +2.07% |
| Warm latency, Golos 08 | +0.33% |
| Warm latency, Golos 12 | -2.13% |
| Ready sampled RSS | +0.94% |
| Warm sampled RSS | -0.24% |
| Peak sampled RSS | +1.86% |

Seven alternating pairs, 15 distinct short Golos clips (75 reference words)
and six further rounds on three selected clips produced 33 measured and 21
warmup response pairs. All full JSON responses matched, including word
metadata. Both arms recorded 0% WER on the 15 clips. The candidate first
cold-start outlier (9.80 s) is retained in the raw record.

Both plain local release builds encountered the same static ORT CoreML linker
issue. The independently produced release code-generation objects were
relinked with identical platform flags plus the Xcode compiler runtime.
The exact relink identities are retained in the JSON. This is descriptive
nonexclusive-host timing with sampled RSS, not an exact physical-memory
high-water measurement or a successful stock Cargo release build. It does not
qualify long recordings, streaming, other hardware, the Candle CPU backend,
or the required manual CI acceptance.
