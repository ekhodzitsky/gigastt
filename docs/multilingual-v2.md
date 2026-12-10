# Explicit GigaAM Multilingual-v2 file profile

GigaAM Multilingual-v2 is a separately selected CPU FP32 full-context RNNT
profile for GNU/Linux x86-64 builds with `v4-mkl`. It is not a replacement
for the default v3 RNNT, the legacy multilingual CTC models, or bilingual
GigaAM v4. There is no automatic fallback, model download, optimized graph
cache, or automatic selection. Native streaming is separately provisioned as described below. Keep each pack in its own directory.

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
and the [MKL runtime guide](v4-pack-validation.md). The
[explicit offline batch CLI](cli.md#explicit-multilingual-v2-offline-batch)
loads one qualified engine and processes files sequentially with a single
fixed language hint (`auto` when omitted). The same per-file limit and
output/source policies apply, without per-file hint overrides.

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
The signed v2.23.0 release provides a [verified full-context bundle](v4-supplemental-delivery.md#verify-and-install-including-offline).
Use the installer and select its `file/` directory. A different export with
the same shapes is not sufficient. Preserve the upstream MIT license and notice
with derived model artifacts.

For manual packaging from exact local exports, start with the
[exact manifest template](../models/templates/gigaam-multilingual-v2.toml)
as `manifest.toml`. The encoder references 501 external, flat regular
initializer files whose basenames are part of the ONNX graph. Put them in the
same directory and generate the separate pinned inventory with the Rust tooling:

```sh
cargo run --quiet --locked --manifest-path scripts/models/model-tools/Cargo.toml --bin multilingual-v2-external-index -- /path/to/multilingual-v2-pack \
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

## Native conditioned streaming

The optional cached streaming profile is separate from the full-context
encoder. Provision both exact packs from the same pinned author checkpoint
and use the same explicit local MKL runtime. Keep the existing default file
and legacy profiles unchanged:

```sh
gigastt serve --model-family gigaam_multilingual_v2 --model-head rnnt \
  --model-precision fp32 --transcript-style e2e --language-hint auto \
  --model-dir /path/to/multilingual-v2-file-pack \
  --v4-mkl-runtime-dir /path/to/runtime \
  --v4-streaming-model-dir /path/to/multilingual-v2-streaming-pack \
  --v4-streaming-future-context-ms 320
```

Install the separate signed [native bundle](v4-supplemental-delivery.md#verify-and-install-including-offline)
and select its `native/` directory in addition to the matching file pack.
For manual packaging, use the official dynamic streaming export (FP32,
maximum context 640 ms, left context 32 frames), the qualified split frontend and step graphs, both
separate decoder and joiner pairs, their respective tokenizers and the three
official metadata files. The token-only fused or advance graphs are not
accepted. Use the [separate conditioned streaming manifest](../models/templates/gigaam-multilingual-v2-streaming.toml)
as `manifest.toml`; its exact external-data closure is generated with:

```sh
cargo run --quiet --locked --manifest-path scripts/models/model-tools/Cargo.toml --bin multilingual-v2-external-index -- --streaming /path/to/multilingual-v2-streaming-pack \
  > /path/to/multilingual-v2-streaming-pack/multilingual_v2_stream_step_external_index.json
```

The step references 532 individually authenticated initializer files, about
3.08 GB in total. The manifest pins their separate 92,685-byte canonical
index; the runtime retains verified buffers when constructing the CPU session.
This is additional to the full-context file pack, not a small overlay. Allow
RAM for both model groups and temporary initialization; there is no download,
provider or graph fallback. Only explicit FP32 GNU/Linux x86-64 CPU support
is qualified. No claims apply to quantization, other platforms or mobile.

The [native WebSocket transport](v4-native-websocket.md) uses the same explicit
`gigastt-native-v4` subprotocol, 16 kHz mono little-endian PCM16, at most one
second per packet, manual Stop, append-only deltas and one terminal final.
Only this family advertises native version 1.5. The legacy v3 and bilingual
native v4 versions and contracts are unchanged. Select explicitly, e.g.
`/v1/ws?model_family=gigaam_multilingual_v2&transcript_style=e2e&future_context_ms=640&language_hint=ru-en`.
Omitting `language_hint` uses the server default. The negotiated `native_v4`
capability contains `language_conditioning` with the exact 32-slot normalized
vector, supported tags, `alias_kz` and `detected_language: false`. This is an
input to recognition, not language detection. Unknown or duplicate query
fields fail before admission. Configure before audio may only confirm the
same effective hint; reconnect to change context, style or language. Stop
flushes and closes the socket; it is not a same-socket reset. The Go and
TypeScript source SDKs support explicit Multilingual-v2 1.5 selection and
typed conditioning metadata; see [Go native conditioning](../sdks/go/README.md#native-conditioned-multilingual-v2-opt-in)
and [TypeScript native conditioning](../sdks/js/README.md#multilingual-v2-native-conditioning-protocol-15).
These examples describe the repository source, not a new Go module tag or npm
package release. Existing unconditioned v4 negotiation remains version 1.4.

For direct Rust sessions use `MultilingualV2StreamingEngine`,
`MultilingualV2StreamingSession`, typed `LanguageHint`, `V4StreamContext`, and
`V4StreamingStyles`. There are at most two independently owned streams and
one serialized CPU execution slot. The session owns all 4 frontend and 100
encoder caches plus selected recurrent head state. `reset` and `set_language`
explicitly discard every PCM, cached feature, acoustic, head and publication
state, even after EOF. The server uses a separate fresh connection instead.
Empty/sub-window packets do not call the acoustic models; final pending complete
Mel frames are padded to context geometry while valid encoder length bounds
recognition. The timestamps use the absolute 40 ms grid and derived selected
label confidence. In native raw output, a standalone SentencePiece delimiter
can share the last frame of the previous word. The next word starts on its
first piece's frame when that frame is later and fits within the word's final
sample bound. This adjustment requires a letter or digit at the beginning
of each of the two adjacent lexical pieces. Words with lexical pieces in the
same frame can still overlap. In native Multilingual-v2 raw WebSocket output,
the optional aggregate confidence uses the original token evidence duration
for each word, with the final end bounded by the accepted audio. This preserves
the delimiter's contribution to both the word score and the aggregate weight
when the displayed onset moves. The score is omitted until a word is
committed, and it uses a plain mean if all evidence durations are zero.
Cancellation is cooperative; in-flight errors discard the packet state
rather than exposing a partially updated transcript.

Qualification is a fixed representative technical parity suite covering five
natural languages, all three supported contexts, both heads, explicit hints,
aliases, interleaved sessions and reset. The artificial RU/EN concatenation is
not natural code-switch speech. Context and packet partitions may change
recognition; neither all-language quality nor full-context equivalence is
claimed.

### Live Go and TypeScript SDK check

Start the native server above with the raw transcript style and 320 ms of future
context. Set both variables to run a real protocol 1.5 session in each SDK.
Use a short Russian speech sample as headerless 16 kHz mono signed PCM16LE.
For example, from the repository root:

```sh
export GIGASTT_TEST_MULTILINGUAL_V2_WS_URL=ws://127.0.0.1:9876/v1/ws
export GIGASTT_TEST_MULTILINGUAL_V2_PCM="$(mktemp)"
ffmpeg -v error -y -i crates/gigastt/tests/fixtures/golos_00.wav -ac 1 -ar 16000 -f s16le "$GIGASTT_TEST_MULTILINGUAL_V2_PCM"
(cd sdks/go && go test -count=1 -run '^TestLiveMultilingualV2$' -v)
(cd sdks/js && npm ci && npm test -- test/live.test.ts -t 'live Multilingual-v2')
```

Each client requests Russian conditioning, sends the speech, and checks for one
nonempty final transcript followed by a completed Stop. The transcript is logged
for comparison. With both variables unset, the normal SDK suites skip this check.
