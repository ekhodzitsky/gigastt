# Explicit GigaAM Multilingual-v2 file profile

GigaAM Multilingual-v2 is a separately selected CPU FP32 full-context RNNT
profile for GNU/Linux x86-64 builds with `v4-mkl`. It is not a replacement
for the default v3 RNNT, the legacy multilingual CTC models, or bilingual
GigaAM v4. There is no automatic fallback, model download, optimized graph
cache, or native streaming. Keep the pack in its own directory.

```sh
gigastt transcribe audio.wav --model-dir /path/to/multilingual-v2-pack \
  --model-family gigaam_multilingual_v2 --model-head rnnt --model-precision fp32 \
  --transcript-style e2e --v4-mkl-runtime-dir /path/to/runtime \
  --language-hint ru-en --format json

gigastt serve --model-dir /path/to/multilingual-v2-pack \
  --model-family gigaam_multilingual_v2 --model-head rnnt --model-precision fp32 \
  --transcript-style raw --v4-mkl-runtime-dir /path/to/runtime \
  --language-hint auto --enable-jobs
```

The profile is greedy, with one CPU inference thread and one file request
slot. It accepts supported audio containers and uses native mono 16 kHz
decoding. Each input must be at least one complete 20 ms frame and at most
30 seconds; a lower server limit still applies. There is no implicit splitting,
VAD, separate speaker routing, hotwords, extra punctuation, ITN, or beam
search. The `e2e` head itself emits model-defined formatting. See the
[HTTP contract](api.md#explicit-multilingual-v2-full-context-file-profile)
and the [MKL runtime guide](v4-pack-validation.md).

## Conditioning, not language detection

Omitting the hint uses `auto`. Tags are case-insensitive, and a
hyphen-separated hint conditions the same encoder with a normalized mixture.
Supported tags are `ru en kk ky uz be fr es ba ka hy ro tk az tg de it nl pl pt tt`.
`kz` is an alias for `kk`. Duplicate spellings are removed before alias
expansion: `ru-ru-en` is the same as `ru-en`, while `kk-kz-en` weights
Kazakh twice as much as English, matching the author model. These inputs do
not return a predicted language or restrict the transcript script. Unknown
tags, empty hints, and weighted maps are rejected rather than ignored.

For Rust, use `gigastt_core::inference::v4::{LanguageHint, MultilingualV2Engine, V4Pcm}`.
`transcribe` selects one style; `transcribe_both` shares the acoustic encode
but uses independent predictor, joiner, and tokenizer state. Public results
retain literal text, token IDs, frame positions, word intervals, and
model-derived confidences. These scores are not calibrated probabilities of
transcript correctness.

## Local pack and resource requirements

Use the exact qualified split files from the pinned
[author source](https://github.com/salute-developers/GigaAM/tree/e9bbf2e773eedd217c6f0d3b89b9728c41332b7d)
and [model checkpoint](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2/tree/c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8).
This is not a downloadable gigastt model bundle. A different export with
the same shapes is not sufficient. Preserve the upstream MIT license and notice
with derived model artifacts.

Start with the [exact manifest template](examples/gigaam-multilingual-v2.toml)
as `manifest.toml`. The encoder references 501 external, flat regular
initializer files whose basenames are part of the ONNX graph. Put them in the
same directory and generate the separate pinned inventory (Python 3.11+):

```sh
python3 scripts/multilingual-v2-external-index.py /path/to/multilingual-v2-pack \
  > /path/to/multilingual-v2-pack/multilingual_v2_encoder_external_index.json
```

The manifest stays below the existing 64 KiB descriptor bound. The separate
82,764-byte inventory pins each initializer by name, length and SHA-256;
the loader checks the inventory's own release hash. It rejects role swaps,
unknown or modified weights, nested paths and symbolic links at asset
basenames. ORT receives authenticated graph bytes and authenticated external
initializer buffers in memory, never an unchecked graph directory.

The graphs plus external weights occupy about 3.12 GB on disk (decimal),
excluding MKL. Loading requires additional temporary RAM while verified
initializer buffers and the CPU ORT session coexist; disk size is not a
memory estimate. This full-context profile is not qualified for low-memory
devices or multiple session slots. The parity evidence covers an explicit
finite fixture matrix, not broad quality, language identification, or
code-switch accuracy.
