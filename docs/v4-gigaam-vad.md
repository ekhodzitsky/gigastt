# Optional GigaAM VAD for v4 files

The [explicit CLI profile](cli.md#optional-gigaam-vad-for-v4-raw-file-transcription)
adds a separate local FP32 GigaAM voice activity detector to the existing raw
GigaAM v4 RNNT FP32 model, on GNU Linux x86-64 with the `v4-mkl` build feature
and the same verified CPU runtime. The full-context route uses a 30-second
cap without the sidecar. Loading and inference errors propagate.

The sidecar processes bounded blocks on the original 16 kHz mono feature grid.
It uses the author's fixed hysteresis, pause merging, padding and long-interval
splitting rules. The resulting regions do not overlap; the RNNT recognizes each
region independently with no cross-region decoder context. A valid speech-free file
returns an empty transcript without a recognizer call. The source length is at
most 120 seconds and each selected region is at most 30 seconds. Results use
the original timeline, including pauses between regions. There is no extra
punctuation, number normalization, resampling policy, or diarization option.

The same opt-in profile works with `transcribe-batch` and `watch`. The sidecar
and RNNT engine load once per run. Each file is processed independently, and
the same per-file limit and original timeline apply. Keep source audio or use
`--move-to` to archive successful inputs. A valid empty transcript is a
successful result, so these commands reject `--delete-source` with this sidecar.

The [server file profile](api.md#optional-gigaam-vad-for-raw-rnnt-server-files)
uses the same sidecar for REST, final-only file SSE, OpenAI-compatible file
transcription and queued jobs. Select it at startup with
`--v4-file-vad-model` / `GIGASTT_V4_FILE_VAD_MODEL`. A positive server duration
limit may lower the 120-second cap. The separate native WebSocket operates
with its own streaming pack.

## Local sidecar bytes

Supply the independently qualified `vad.onnx` (8,052,754 bytes, SHA-256
`d5ac0e5a2382f66ad8a9a104afe17ec3e19312d3e2a3b57596fffef20f699e16`). It is
not bundled or fetched by the gigastt executable. The signed
[v2.23.0 VAD bundle](v4-supplemental-delivery.md#verify-and-install-including-offline)
provides those exact bytes through explicit local or HTTPS installation. Arbitrary custom, differently exported, or
symlinked graph files are not accepted. The sidecar is distinct from the RNNT
model directory and has no external ONNX data files or optimized cache.

The original assets are `vad.safetensors` and `vad_config.json` in the
[pinned official model revision](https://huggingface.co/ai-sage/GigaAM-v4/tree/9fe3ebf50c9e0cce5eed60d546938632238b6a96)
(MIT). The checkpoint SHA-256 is
`fd8dfeba717992416d7f76689977c4ae9e9cc99737c1853ed625355b9f2bf692`. The
[official exporter](https://github.com/salute-developers/GigaAM/blob/e9bbf2e773eedd217c6f0d3b89b9728c41332b7d/gigaam/vad_utils.py)
was used unmodified with PyTorch 2.9.1 CPU, ONNX 1.19.1, and the default opset
17 and dummy inputs. In an environment with that pinned source and those
export dependencies, run from the directory containing the two verified
assets:

```python
import json
import torch
from gigaam.vad_utils import GigaAMVAD
from safetensors.torch import load_file

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.set_default_dtype(torch.float32)
torch.manual_seed(0)
with open("vad_config.json", encoding="utf-8") as config:
    vad = GigaAMVAD(json.load(config))
vad.load_state_dict(load_file("vad.safetensors", device="cpu"), strict=True)
vad.eval().to_onnx("vad-export", dtype=torch.float32)
```

Check the graph hash before using it. A differently built environment is not
promised to export the same bytes.

## Evidence and limits

The native sidecar reproduced the reference threshold decisions and source
sample boundaries on 11 fixed inputs, including both short genuine `нет` and
`да` clips, exact digital silence, and two recordings over 30 seconds (one an
explicit synthetic composition). A separate matched raw RNNT comparison on
four of those inputs retained the 41 reference-word occurrences recognized
correctly by the diagnostic non-VAD partitions. On those four cases, the
normalized word-edit total was unchanged (10 with and 10 without VAD), and both
singleton words stayed intact. Some wrong output still changed. The comparison
used fixed non-VAD partitions at 30 seconds for longer inputs; it was not a
comparison against an existing default long-file mode. These tests do not show
that VAD improves overall accuracy, eliminates a particular hallucination, or
preserves all speech on an unseen recording. Check important material and keep
the original recording.
