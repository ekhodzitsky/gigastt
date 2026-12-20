# Portable v4 source build

The `v4-portable` Cargo feature runs the v4 acoustic frontend in Rust. It
requires the usual native build dependencies and ONNX Runtime. Prepare a
verified [FP32 RNNT file pack](v4-rnnt-delivery.md#verify-and-install) before
running offline recognition.

```sh
cargo build --locked -p gigastt --features v4-portable
target/debug/gigastt --offline transcribe audio.wav \
  --model-family gigaam_v4 --model-head rnnt --transcript-style e2e \
  --model-dir /path/to/verified/file
```

The feature also enables the source-build [CTC, Multilingual-v2, and VAD
profiles](v4-supplemental-delivery.md#supported-scope). When following their
examples, omit `--v4-mkl-runtime-dir` and unset
`GIGASTT_V4_MKL_RUNTIME_DIR` to select the Rust frontend. GNU Linux x86-64
builds still accept an explicit [verified MKL
runtime](v4-pack-validation.md#optional-experimental-cpu-acoustic-frontend).
The CLI default model family remains v3. v4 model packs require FP32 graphs.

Full-context word timestamps follow the first and last spoken token. Standalone
punctuation stays in the transcript and confidence calculation. A token that
combines letters and punctuation keeps its original frame.

See the [weight-only INT8 experiment](v4-int8-experiment.md) for the measured
recognition, timing and runtime trade-offs.
