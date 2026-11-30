# Explicit GigaAM v4 full-context CTC

Use `--model-family gigaam_v4 --model-head ctc --model-precision fp32`
with `--transcript-style raw` or `e2e`, `--model-dir PATH`, and
`--v4-mkl-runtime-dir PATH`. This experimental file profile is available
on GNU Linux x86-64 with the `v4-mkl` Cargo feature. It does not change
the default v3 model or select a model automatically.

Install the signed [v2.23.0 CTC bundle](v4-supplemental-delivery.md#verify-and-install-including-offline)
and select its `file/` directory. The same bundle includes the `native/`
directory for the matching cached streaming profile.

For manual packaging, prepare the exact local split pack using the
[official GigaAM source revision](https://github.com/salute-developers/GigaAM/tree/e9bbf2e773eedd217c6f0d3b89b9728c41332b7d)
and the [official CTC checkpoint and configuration](https://huggingface.co/ai-sage/GigaAM-v4/tree/5b81216afa29c8b5a1a3e64c424c8416e18c1e5b)
(MIT; checkpoint SHA-256
`f82cd5d3ef5158ac0318a21c207129da04040a191ca1c49078192826e3c01eed`).
The qualified graphs are CPU FP32 opset 17 exports of the full-context
encoder with lengths and each official CTC head with its log-softmax
output. The fused official CTC export returns argmax labels only and cannot
replace these graphs or provide confidence. The runtime does not automatically download
or build a pack. A differently exported graph is not accepted merely
because it declares the same inputs.

The pack manifest is separate from the RNNT manifest. Set
`schema_version = 1`, `family = "gigaam_v4"`, `head = "ctc"`,
`styles = ["raw", "e2e"]`, `mode = "full_context"`,
`precision = "fp32"`, `provider = "cpu"`, and `abi = "v4_ctc_split_v1"`.
Set `[provenance]` to the source repository URL, commit and model
repository/revision above (keys `source_repository`, `source_revision`,
`model_repository`, `model_revision`, `checkpoint_sha256`, `license`);
the model repository is `ai-sage/GigaAM-v4` and the license is `MIT`.

Each section below `artifacts` declares a safe local basename `file`, the
exact number of `bytes`, and the lowercase `sha256`:

| Role | Bytes | SHA-256 |
|---|---:|---|
| `encoder` | 951218059 | `7e57b039b134cd1cbc8570086353cf1b9b2bdd921d557fa647ad437c689dc04a` |
| `raw_ctc` | 188265 | `ab41d2d5188ca24fe15d69533306f74bd725bd318e3a90ba978d83a3936be10f` |
| `e2e_ctc` | 449728 | `e678c6373d389176a908c625c0ceaa97b5ff95091e671b5e69a8cc589972d1be` |
| `config` | 5517 | `e4fb0cf68ebe043cd456409352c311c8e946d3fc3a8dd3d7239925ba36020588` |

All four exact artifacts are verified, including the other style. No
external ONNX data, optimized-cache substitution, automatic precision or
provider fallback, or legacy pack selection is accepted. The explicit local
MKL runtime has the same [verification requirements](v4-pack-validation.md)
as RNNT. Even an unused head must be present and match its qualified digest.

## Output contract

The raw head has 61 classes (blank 60), and the e2e head has 146 classes
(blank 145). Both have a literal space at ID zero, not a SentencePiece
separator. The decoder selects the first argmax at each **valid** frame,
collapses consecutive equal labels, then removes blanks. A blank between
two equal nonblank labels keeps both occurrences. Each emitted character
retains its first frame and the exponential of that frame's selected
log-probability. This score is not a calibrated accuracy probability.

The Rust `V4CtcEngine` exposes character IDs, times, model scores, the exact
text, and words. Words are separated by literal spaces; case and punctuation
come from the model. A word spans the first character's frame start through
the last character's frame end on the valid-duration / valid-frame grid.
Word scores average the constituent character scores; the overall score
is their duration-weighted mean, omitted with no words. This grouping and
confidence policy is gigastt's. It does not imply an alignment to human
word-level timestamps. Extra physical padding is not interpreted as valid
audio, and no padding is implicitly appended.

Use the [file CLI and API](cli.md#explicit-v4-full-context-file-profile)
for supported files of 20 ms to 30 s, or a lower configured server limit.
The [explicit CTC batch CLI](cli.md#explicit-v4-ctc-offline-batch) loads one
engine for sequential file requests with the same 30-second per-file limit.
The server reports `gigaam-v4-ctc-raw-fp32` or
`gigaam-v4-ctc-e2e-fp32`. The normal REST/JSON and final-only SSE expose words
and scores, not raw logits or character traces. OpenAI compatibility
does not provide character scores or verbose Whisper metadata. There is
no beam/hotword decoding, language hints, sidecar
postprocessing, or binding-specific CTC API in this profile. Existing
multilingual v3 CTC choices retain their original behavior.

The split graphs were checked against the fixed official PyTorch CPU
reference for Russian and English short and long clips, both orders of a
synthetic Russian/English concatenation, and three length controls. This
checks the export/decoding machinery; it does not establish recognition
quality for natural code-switching or a performance claim.


## Native cached streaming

Use the same verified full-context CTC pack and a distinct side-loaded
streaming pack with the same recognition head. Do not point native streaming
at a full-context encoder. The native server uses the fixed cached
`v4_ctc_streaming_split_v1` ABI, FP32 CPU batch one, and 160/320/640 ms
future-context options with left context 32. Its manifest uses the same
provenance as above, `mode = "streaming"`,
`future_context_ms = [160, 320, 640]`, `left_context_frames = 32`, and
`state_schema = "v4_zapformer_cache_v1"`. Specify both styles.

| Artifact role | Bytes | SHA-256 |
|---|---:|---|
| `frontend` | 3228802 | `762ef12ec156800fa0c9bc35a5646cb6042fae2c00f66a035bb16aeae92e2712` |
| `step` | 948135257 | `0de22214c7731879c5d6772137c08c631151d8589c3cf02355faa4f81063b96b` |
| `raw_ctc` | 188265 | `ab41d2d5188ca24fe15d69533306f74bd725bd318e3a90ba978d83a3936be10f` |
| `e2e_ctc` | 449728 | `e678c6373d389176a908c625c0ceaa97b5ff95091e671b5e69a8cc589972d1be` |
| `official_state_manifest` | 6261 | `da4309ebe4832f3de688ca5db2098ec087a11b410d784d369421f2f82b1c3c90` |
| `official_manifest_alias` | 6261 | `da4309ebe4832f3de688ca5db2098ec087a11b410d784d369421f2f82b1c3c90` |
| `official_saved_config` | 3194 | `6fc3dcc746bf20c1a1904fb2727333e35f98a504e173426e238e511981e17773` |

The two official manifest JSONs and saved YAML are pinned provenance only;
the native runtime opens the four split graph files. It does not execute the
fused labels-only export. The vocabulary is the corresponding literal
character table with a separate final blank (raw ID 60, e2e ID 145). Valid
frame scores are used for the first-argmax CTC decoder. The previous valid
label, including blank, persists across packets, so a repeated character
without an intervening blank is not emitted twice. EOF trimming and
40 ms absolute frames follow the [native core contract](v4-native-streaming.md).
The selected-label/word confidence is derived from the model log probabilities,
not an author-provided confidence or calibrated accuracy estimate.

For example, use `--model-head ctc --v4-streaming-model-dir /path/to/ctc-native-pack`
alongside the usual file/profile/runtime options. See the
[native WebSocket contract](v4-native-websocket.md); the native client's
selected head must match the server. There is no hidden RNNT or legacy
fallback, automatic CTC pack download, VAD, beam decoder, or generic
arbitrary-graph support.
