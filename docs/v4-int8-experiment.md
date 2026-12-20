# v4 RNNT weight-only INT8 storage experiment

The encoder stores 22 matrices in signed INT8 and uses FP32 activations and MatMul. It occupies 674,622,509 bytes, 29.08% below the signed FP32 encoder (951,218,063 bytes) and close to the previous dynamic INT8 experiment (674,630,653 bytes). The prototype remains a local research candidate. Both warm runs were slower than dynamic INT8, and release qualification would need broader recognition and platform evidence.

## Reproduction

1. Start with the signed `gigaam-v4-rnnt-fp32-cpu-v1` file pack. The encoder SHA-256 is `62fd1735d1a3cf45d83d525c1857fd5df807be9c5d38cd61a5af52f9de2888b6`. The previous dynamic INT8 encoder is `5b2f65d8e34a1657abf3e13fabd99a0ad663d3e3d012d32b2332087aeb12b046`.
2. In graph order select the two plain `MatMul` nodes under `/encoders.1/layers.N/feed_forward1/` for layers 0 through 10. Require one consumer per constant FP32 right-hand initializer and shape `1024×4096` or `4096×1024`.
3. For each column, compute `max(abs(weight)) / 127` in FP32, or use `1.0` for an all-zero column. Divide by the column scale, round ties away from zero and store the result as signed INT8. Add `DequantizeLinear` with a vector of FP32 scales, `axis=1` and implicit zero. Redirect only the MatMul weight input. Keep the 185 MatMul nodes and check that exactly 22 `DequantizeLinear` nodes were added. Verify the input and output definitions and load against the v4 RNNT encoder ABI.
4. The Rust prototype uses the existing `gigastt-quantize` ONNX protobuf schema, with the original MatMul names and outputs. Its encoder SHA-256 is `57983e61ae071216dcc0c08692761276cccaaa0b980236c310714bb2a6ad9eb5`. The local evidence bundle contains the exact serializer source, dependency lock, graph inventory, recipe, raw results and checksums.

## Matched recognition and timestamps

The Rust probe from base `b71155a0` used RFFT320 and the same raw and e2e decoders for every arm. Its SHA-256 is `0642ea0a66d870ff8ae4ca09d17cb7ced8a0348f3f28d5088e89b7686b180cab`. The frozen holdout covers 300 Russian recordings (1,542.65 s, 2,896 scored words) from Golos farfield, SOVA RuDevices, FLEURS Russian, Common Voice Russian and OpenSTT calls. It includes 250 unfiltered and 50 critical-word recordings. The held test set was the same for all comparisons.

| Arm | Raw errors and WER | E2E errors and WER |
| --- | ---: | ---: |
| FP32 | 177 / 6.112% | 181 / 6.250% |
| Dynamic INT8 | 179 / 6.181% | 181 / 6.250% |
| Weight-only INT8 | 178 / 6.146% | 182 / 6.285% |

The raw candidate recovered the exact word «нет» in one SOVA recording where dynamic INT8 emitted «нету». Compared with FP32, the candidate had no losses in the study's critical-word metric. The aggregate critical-word slice had 45 raw and 42 e2e word errors in every arm.

Timestamp analysis used the common files with equal token IDs across all three arms. Relative to FP32, word shifts fell from 86 to 26 on 2,785 raw words (293 files) and from 84 to 31 on 2,693 e2e words (286 files). Maximum e2e drift fell from 279.3 to 79.8 ms. These are differences from the FP32 boundaries before the punctuation-timing fix. The corpus has no manual acoustic boundaries.

## Diagnostic runtime

Apple M1 Pro, macOS 26.1, ONNX Runtime 1.31.0 CPU EP, graph optimization Level 3, serial execution, one intra-op and one inter-op thread. The Rust probe is a dev build linked to native ONNX Runtime. Separate processes ran in dynamic, weight-only, weight-only, dynamic order. Each primed the model on 18 clips (76.93 s audio) and timed a second pass including the frontend and both heads. Concurrent local builds make this a diagnostic measurement.

| Arm | Warm pass, summed per-record latency | Whole-process peak RSS |
| --- | ---: | ---: |
| Dynamic INT8 | 10.92 s / 10.91 s | 2.48 / 1.99 GiB |
| Weight-only INT8 | 12.23 s / 15.79 s | 2.30 / 1.98 GiB |

The candidate was 12% slower in its faster run and 28% slower on the mean. Peak RSS varied between repeats. Disk savings alone do not establish runtime memory savings.
