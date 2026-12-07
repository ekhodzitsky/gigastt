# API

For installation and a first request, see the [README](../README.md).

gigastt exposes WebSocket (streaming), REST, and SSE on a single port (default `9876`).
Machine-readable specs: [`docs/asyncapi.yaml`](asyncapi.yaml) (WebSocket) and
[`docs/openapi.yaml`](openapi.yaml) (REST).

## WebSocket — streaming

The following describes the default legacy wire protocol. A separately
provisioned [native v4 WebSocket profile](v4-native-websocket.md) requires
an explicit subprotocol offer and reports version 1.4; it never falls back
to this legacy path.

Connect to `ws://127.0.0.1:9876/v1/ws`, send PCM16 audio frames, receive incremental
partials. This is **buffered/chunked over an offline RNN-T**, not a native streaming
AM. Encoder geometry (do not change without a new protocol version): stride
**0.8 s**, max window **2.5 s**, left context **1.5 s**. The first decode cannot
run before ~0.8 s of new audio. The 2026-08-14 corpus TTFP p50
(~0.82–1.65 s) and the ~11–15 pp stream-minus-file WER gap are historical:
that run predates stable-prefix, and no current corpus Δ is published.
Measurement:
[docs/benchmarks.md](benchmarks.md#streaming-measurement-protocol). This section is the human-readable protocol reference; the
machine-readable schema (same fields, same error codes) lives in
[`docs/asyncapi.yaml`](asyncapi.yaml). Field-level source of truth:
`crates/gigastt-core/src/protocol/mod.rs`.

```
Client                            Server
  |-------- connect --------------> |
  | <------- ready ----------------- |  {type:"ready", model, version, supported_rates, ...}
  |------- configure (optional) --> |  {type:"configure", sample_rate:16000}
  |-------- binary PCM16 ---------> |
  | <------- partial --------------- |  {type:"partial", text, words[], ...}
  |-------- binary PCM16 ---------> |
  | <------- final ----------------- |  {type:"final", text, words[], ...}
  |--------- stop ----------------> |  {type:"stop"}
  | <------- final ----------------- |  trailing words flushed, then the client closes
```

**Versioning.** Protocol messages are discriminated by the `type` field; the
current version is `1.3`, reported in `ready.version`; `ready.min_protocol_version`
is `1.0`, and clients configuring `1.0`, `1.1` or `1.2` remain supported. Version 1.3 adds optional `endpoint_silence_ms`. Version 1.2 adds
committed/tentative text and a per-utterance commitment policy. New fields are additive
only — never removed or renamed — so clients must ignore fields they do not
know. A client may announce its version via `configure.protocol_version`; an
unsupported value is rejected with `unsupported_protocol_version`.

The Go and TypeScript SDKs distinguish a Stop request from a completed Stop.
For the current dialect, the terminal Final must carry
`endpoint_reason: "stop"`; an earlier automatic Final or an Error followed by
disconnect is not successful completion. The compatibility rules for older
servers (including completed legacy sessions without a normal close frame)
are documented in the [Go SDK](../sdks/go/README.md#stop-completion-by-wire-dialect)
and [TypeScript SDK](../sdks/js/README.md#stop-completion-by-wire-dialect).

### Server → Client messages

#### `ready`

Sent immediately after the WebSocket handshake, before any audio is accepted.

```json
{
  "type": "ready",
  "model": "gigaam-v3-rnnt",
  "sample_rate": 48000,
  "version": "1.3",
  "min_protocol_version": "1.0",
  "supported_rates": [8000, 16000, 24000, 44100, 48000],
  "diarization": false,
  "max_session_secs": 3600,
  "idle_timeout_secs": 300
}
```

| Field | Type | Meaning |
|---|---|---|
| `model` | string | Loaded head: `gigaam-v3-rnnt`, `gigaam-v3-e2e-rnnt`, `gigaam-multilingual-ctc`, or `gigaam-multilingual-large-ctc` |
| `sample_rate` | integer | Default input rate in Hz (48000 for backward compatibility) — used when no `configure` overrides it |
| `version` | string | WebSocket protocol version (semver-lite `major.minor`) |
| `supported_rates` | integer[] | Accepted input sample rates in Hz; omitted if empty. Use it instead of hardcoding a rate list |
| `diarization` | boolean | `true` when the speaker-encoder model is loaded and diarization can be enabled per session; omitted when `false` |
| `min_protocol_version` | string | Oldest protocol version the server accepts; omitted when equal to `version` (only one version supported) |
| `max_session_secs` | integer | Wall-clock session cap (`--max-session-secs`); `0` means disabled. Always sent — plan long recordings around it instead of discovering it via close 1008 |
| `idle_timeout_secs` | integer | Idle timeout (`--idle-timeout-secs`): close 1001 after this many seconds without frames. Always sent |

#### `partial` / `final`

Both carry the same `TranscriptSegment` payload; `final` means the utterance is
complete (true endpointing: VAD silence, decoder blank-run without VAD, or
`stop`/shutdown). The encoder window (2.5 s by default; `--stream-max-window-secs`)
**never** produces `final` — it commits a stable prefix as a non-final `partial`
so long monologues stay one utterance for voice assistants.

```json
{
  "type": "final",
  "text": "Привет, как дела?",
  "committed": "Привет, как дела?",
  "tentative": "",
  "timestamp": 1712700001.456,
  "is_final": true,
  "confidence": 0.95,
  "words": [
    {"word": "привет", "start": 0.0, "end": 0.4, "confidence": 0.97},
    {"word": "как", "start": 0.5, "end": 0.7, "confidence": 0.93},
    {"word": "дела", "start": 0.8, "end": 1.1, "confidence": 0.95}
  ]
}
```

| Field | Type | Meaning |
|---|---|---|
| `text` | string | Joined transcript text (see post-processing below) |
| `committed` | string | Immutable prefix of the current utterance; starts empty after each `final` |
| `tentative` | string | Revisable suffix, including its separating space; `text` is exactly `committed + tentative` |
| `timestamp` | number | Unix time (seconds) when the segment was produced |
| `is_final` | boolean | Mirrors the `type` discriminator (`true` in `final`) |
| `speech_final` | boolean | Present and `true` only on true utterance ends; omitted on partials |
| `truncated` | boolean | Present and `true` only when a session cap or shutdown cut the utterance. The `final` still carries the recognized text (`committed == text`). Omitted when false. This is not a failed empty session |
| `endpoint_reason` | string | Optional on finals: `vad` \| `blank` \| `stop` |
| `confidence` | number | Segment-level confidence: the duration-weighted mean of `words[].confidence` (plain mean when all word durations are zero). Omitted when the segment has no words. It is an average of per-word softmax scores — not a calibrated probability |
| `words[]` | object[] | Per-word detail; may be empty on flushed/empty finals |

Each `words[]` entry:

| Field | Type | Meaning |
|---|---|---|
| `word` | string | Recognized word (char pieces on `rnnt` / `ml_ctc*`, BPE on `e2e_rnnt`; raw decoder casing) |
| `start` / `end` | number | Word boundaries in seconds from the start of the stream |
| `confidence` | number | Mean softmax confidence over the tokens that make up the word, 0.0–1.0. Real decoder output — use it instead of a hardcoded constant |
| `speaker` | integer | Zero-based speaker label; present only when diarization is active |

**Transcript post-processing.** `partial` messages are always the raw decoder
hypothesis (lowercase, no punctuation) and may change with more audio. `final`
messages are enriched at the finalization boundary when the server has the
resources loaded: inverse text normalization (number-words → digits), then
punctuation/casing restoration (`--punctuation` / `--itn`; default `auto` = on
for the bare `rnnt` head, off for `e2e_rnnt` which is already punctuated). The
`words[]` payload always keeps the raw decoder output — only the joined `text`
is rewritten. With explicit `stable_prefix`, only the remaining tentative text
is post-processed at Final; previously committed bytes stay unchanged. The same
applies to SSE `final` events on `/v1/transcribe/stream` (server post-processing
defaults, with a per-request `commit_policy` query parameter).

**Text commitment.** Choose `commit_policy` before sending WS audio, or pass it
as a query parameter on native SSE. Values are case-insensitive; canonical wire
tokens use lowercase with underscores. The default is `auto`.

| Policy | Behavior |
|---|---|
| `auto` | Uses `on_finalize` while ITN or an available punctuation model is enabled for the session; otherwise exposes the existing window-commit prefix. Preserves the historical `text` output. |
| `on_finalize` | Every partial has `committed: ""` and `tentative: text`. A successful Final commits the entire processed utterance. Internal window slides still bound encoder memory. |
| `stable_prefix` | Enables the existing stable-prefix window algorithm even if `--stream-stable-prefix=false`. Committed bytes only grow until Final; final text processing applies only to the uncommitted tail. |

The stable-prefix algorithm compares two successive hypotheses with a right-edge
horizon; its existing bounded-buffer fallback still applies. Once emitted,
committed bytes stay fixed even if later audio would support a different spelling.
Policies control text visibility, not endpoint detection: VAD/blank endpoints
and `stop` still follow `endpoint_mode`. A successful Final has `committed == text`
and `tentative == ""`. A session cap or shutdown does too, and sets `truncated: true`
instead of replacing that text with an empty failed final. The next utterance starts
with an empty committed prefix.
Cancellation partials remain provisional; cancellation does not commit their tail.

```json
{"type":"partial","text":"привет мир","committed":"привет","tentative":" мир"}
```

Concatenate the two fields directly, without inserting or stripping spaces.
Clients that only read `text` continue to work; the new fields are always strings,
including when empty.

#### `error`

```json
{"type": "error", "message": "Server busy, try again later", "code": "timeout", "retry_after_ms": 30000}
```

| Field | Type | Meaning |
|---|---|---|
| `message` | string | Generic user-facing description (internal details are never leaked) |
| `code` | string | Machine-readable code — branch on this, not on `message` (table below) |
| `retry_after_ms` | integer | Suggested backoff in milliseconds; present only for transient backpressure (`timeout` on pool saturation). Honor it instead of guessing a retry delay |

### Client → Server messages

#### `configure`

Optional; must be sent **before the first audio frame** (otherwise the server
replies with `configure_too_late` and keeps the previous settings).

```json
{"type": "configure", "sample_rate": 16000, "punctuation": false, "itn": false}
```

| Field | Type | Meaning |
|---|---|---|
| `sample_rate` | integer | Input rate in Hz; must be one of `ready.supported_rates`, else `invalid_sample_rate` (the session continues at the previous rate) |
| `diarization` | boolean | Enable speaker diarization for this session (requires `ready.diarization: true`) |
| `protocol_version` | string | Version the client wants to speak; unsupported values are rejected with `unsupported_protocol_version` and the server ends the session |
| `punctuation` | boolean | Per-session punctuation/casing override for `final` segments only. `true` on a server without a punctuation model is a graceful no-op — finals stay raw, no error |
| `itn` | boolean | Per-session inverse text normalization override (`final` segments only) |
| `endpoint_mode` | string | `auto` \| `assistant` \| `manual` — overrides server `--endpoint-mode` for this session |
| `endpoint_silence_ms` | integer | Decoder blank-run duration, 40–2000 ms (default 600); rounded up to 40 ms frames. Auto mode without VAD only. Omitted keeps the current session value. Invalid range returns `invalid_endpoint_silence_ms` without applying that configure message. |
| `min_silence_ms` | integer | Per-session VAD trailing silence (ms); ignored if server has no VAD |
| `commit_policy` | string | `auto` \| `on_finalize` \| `stable_prefix`; omitted = keep the current policy (initially `auto`). Invalid values yield `invalid_commit_policy` without changing the configuration |

All fields are optional. Omitting a field keeps the server default; repeated
`configure` messages compose (an absent field leaves the previous value).

#### `stop`

```json
{"type": "stop"}
```

Asks the server to **finalize the session**: it decodes any audio still buffered
since the last partial (trailing words are not lost), emits one last `final`
message — possibly with empty `text` if nothing was pending — then attempts a
normal WebSocket close (1000) with a bounded write. The correct end-of-stream
pattern is: send `stop`, wait for the terminal `final`, then complete the
server's close handshake or close the socket yourself. Do **not** close
immediately after the last audio frame or insert a fixed drain delay — the
`final` after `stop` is the explicit, lossless end marker.

#### Binary audio frames

Raw PCM16 signed little-endian, mono, at the negotiated rate (default 48 kHz;
resampled to 16 kHz internally). Frame size up to `--ws-frame-max-bytes`
(default 512 KiB ≈ 16 s at 16 kHz). Odd-length frames are fine — the trailing
byte is carried into the next frame. Empty frames are tolerated up to a
per-session cap (1000) and then closed with `policy_violation` + close code
1008.

### Keepalive

The server sends a WebSocket **ping every 30 s** and closes the connection after
**2 consecutive pings** with no inbound frame in between (≈ 90 s detection of a
half-open peer). Any inbound frame — pong, binary audio, or text — counts as
liveness and resets the counter. Standard WS clients answer pings automatically;
you do not need to send your own pings.

### Error codes

Codes emitted on the WebSocket (`error` message, sometimes followed by a close
frame). The same enum is declared in [`docs/asyncapi.yaml`](asyncapi.yaml).

| Code | Session after | Meaning |
|---|---|---|
| `timeout` | ends (never opened) | Pool saturation: no inference slot freed within the checkout window (default 30 s). `retry_after_ms` is set — wait and reconnect |
| `pool_closed` | ends | Server is shutting down, pool closed to new sessions |
| `idle_timeout` | ends (close 1001) | No frames for `--idle-timeout-secs` (default 300 s) |
| `max_session_duration_exceeded` | ends (close 1008) | Wall-clock session cap `--max-session-secs` (default 3600 s) hit. A `final` with `truncated: true` is sent first and keeps the committed text; the error only explains the close |
| `policy_violation` | ends (close 1008) | Empty-frame spam (over 1000 empty binary frames) |
| `inference_timeout` | ends | One inference run exceeded `--inference-timeout-secs` (default 600 s) |
| `cancelled` | ends | In-flight decoding was cancelled by disconnect or shutdown; the last available `partial` is sent first when the socket is writable |
| `inference_error` | continues for chunk errors; closes on failed stop | A failed stop preserves readable partial text, emits this error, and closes with code 1011 without a successful `final` |
| `inference_panic` | continues for chunk panics, state reset; closes on failed stop | A chunk panic resets decoder context; already-received `final`s remain valid. A stop panic preserves readable partial text and closes with code 1011 without a successful `final` |
| `configure_too_late` | continues | `configure` arrived after the first audio frame; previous settings kept |
| `invalid_commit_policy` | continues | Unknown text commitment policy; previous settings kept. Native SSE returns HTTP 400 before decoding |
| `invalid_sample_rate` | continues | Rate not in `supported_rates`; previous rate kept |
| `invalid_endpoint_silence_ms` | continues | `endpoint_silence_ms` outside 40–2000; configure message not applied |
| `invalid_endpoint_mode` | continues | `endpoint_mode` not one of `auto` / `assistant` / `manual`; previous mode kept |
| `unsupported_protocol_version` | ends | Client requested a protocol version the server does not speak |
| `payload_too_large` | — | REST/SSE surface (body over `--body-limit-bytes`). On WS, an oversized frame is rejected by the transport with close code 1009 instead |

### Close codes

| Code | When |
|---|---|
| 1000 Normal Closure | Successful explicit `stop` after its terminal `final`; the server attempts a bounded close-frame write |
| 1001 Going Away | Graceful shutdown drain (SIGTERM), `idle_timeout`, or keepalive ping timeout. Shutdown flushes a `final` with `truncated: true` first (committed text kept); idle and ping timeouts do not |
| 1008 Policy Violation | `max_session_duration_exceeded`, `policy_violation` |
| 1009 Message Too Big | A frame exceeded `--ws-frame-max-bytes` |
| 1006 Abnormal Closure | Never sent by the server — the client observes it when an established socket drops with no close frame (process killed, crash, middlebox). Do not confuse it with an *upgrade refusal*: while the model is still loading, `/v1/ws` answers HTTP 503 `{"code":"initializing"}` before any socket exists — poll `/ready` and retry later instead of killing the process; during graceful-shutdown drain the upgrade is likewise refused with HTTP 503 `{"code":"shutting_down"}`, which is final — do not retry, the server is exiting. If the port listens but even `/health` fails, suspect an orphaned process holding the port — see [troubleshooting](troubleshooting.md) |

### Session lifecycle: `/health` vs `/ready`

Use the HTTP probes to drive client-side state machines — do not spawn
`gigastt --version` or guess from TCP connectability:

- `GET /health` — **liveness**. Returns 200 as soon as the listener is up,
  including during first-run lean INT8 model download / session load, when it is
  served by a minimal bootstrap responder:
  `{"status":"ok","model":"loading","version":"2.18.0"}`. Once the engine is up:
  `{"status":"ok","model":"gigaam-v3-rnnt","variant":"rnnt","version":"2.18.0","punctuation":true,"itn":true}`.
  The `version` field is present in **both** phases — use it for version gates
  instead of executing the binary.
- `GET /ready` — **readiness**. 200 `{"status":"ready","pool_available":N,"pool_total":M}`
  when at least one inference slot is free; 503 with
  `{"status":"not_ready","reason":"initializing"}` while the model loads,
  `"pool_exhausted"` when all slots are busy, or `"shutting_down"` during drain.
  Gate first audio on `/ready`, gate process liveness on `/health`.

### Session and frame limits

Defaults; every limit is a CLI flag with a matching `GIGASTT_*` env var
(see `gigastt serve --help`):

| Limit | Default | Behavior at the limit |
|---|---|---|
| `--pool-size` | 2 | Concurrent inference sessions (edge / low-RAM: use `1`); the next connect waits up to 30 s, then `timeout` + `retry_after_ms` (WS) or 503 + `Retry-After` (REST). Pool > 1 costs RAM and can cost ~10–20% single-job RTF |
| `--idle-timeout-secs` | 300 | No frames for 5 min → `idle_timeout` + close 1001. Streaming silence (quiet PCM) keeps the session alive — silence is still audio |
| `--max-session-secs` | 3600 | Wall-clock cap → `max_session_duration_exceeded` + flushed `final` + close 1008. `0` disables |
| `--ws-frame-max-bytes` | 512 KiB | Larger frame → close 1009 |
| `--inference-timeout-secs` | 600 | One hung inference run → `inference_timeout`, session ends |

**Long sessions (interviews over an hour):** the 1-hour cap is the default, not
a hard limit — raise `--max-session-secs` (or set `0`) and keep frames flowing
so the idle timeout never trips. Reconnecting on the cap is also safe: the
server flushes a `final` before closing, so nothing recognized is lost. See
[troubleshooting](troubleshooting.md) for the failure scenarios these limits
produce. In-process embedding is covered in [quickstarts](quickstarts.md);
ONNX Runtime linking trade-offs are in [embedding-packaging](embedding-packaging.md).

## REST

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Liveness check. Reports the loaded head + effective punctuation/ITN policy (`{"status":"ok","model":"gigaam-v3-rnnt","variant":"rnnt","punctuation":true,"itn":true,...}`). During first-run model download it stays up with `model:"loading"`. |
| `/ready` | GET | Readiness probe (200 when the engine pool is ready; 503 `initializing` while the model loads, `pool_exhausted` when saturated) |
| `/v1/models` | GET | Model info (encoder type, pool size, capabilities, `execution_provider` of the provider that actually loaded) |
| `/v1/transcribe` | POST | File transcription, full JSON response or export format |
| `/v1/transcribe/stream` | POST | File transcription with SSE streaming |
| `/v1/audio/transcriptions` | POST | OpenAI-compatible upload. `model` is accepted and ignored. Default body is `{"text":"..."}`. No speaker labels — see [Which endpoint returns which fields](#which-endpoint-returns-which-fields) |
| `/v1/jobs` | POST | Submit an asynchronous transcription job (requires `--enable-jobs`) |
| `/v1/jobs/{id}` | GET | Poll job status and progress |
| `/v1/jobs/{id}` | DELETE | Cancel a queued or processing job |
| `/v1/jobs/{id}/result` | GET | Fetch the finished transcription |
| `/v1/jobs/{id}/events` | GET | SSE stream of progress / done / failed / cancelled |
| `/v1/ws` | GET | WebSocket upgrade for live partials (buffered RNN-T; WER ≠ batch) |
| `/v1/admin/reload` | POST | Hot-reload the inference engine from the boot recipe (loopback peers only — see [Admin reload](#admin-reload)) |
| `/metrics` | GET | Prometheus metrics (enabled with `--metrics`). Served on the separate `--metrics-listen` port (default `127.0.0.1:9090`), not the main API port. |

```sh
# Full JSON
curl -X POST http://127.0.0.1:9876/v1/transcribe \
  -H "Content-Type: application/octet-stream" --data-binary @recording.wav
# {"text":"Привет, как дела?","words":[{"word":"Привет,","start":0.5,"end":0.9,"confidence":0.97}, ...],"confidence":0.94,"duration":3.5}

# SSE streaming (commit_policy is optional; default auto)
curl -X POST 'http://127.0.0.1:9876/v1/transcribe/stream?commit_policy=on_finalize' \
  -H "Content-Type: application/octet-stream" --data-binary @recording.wav
# data: {"type":"partial","text":"привет как","committed":"","tentative":"привет как"}
# data: {"type":"final","text":"Привет, как дела?","committed":"Привет, как дела?","tentative":"","confidence":0.94}

# OpenAI-compatible (llama-swap, Hermes Agent, OpenAI SDKs with custom base_url)
curl -X POST http://127.0.0.1:9876/v1/audio/transcriptions \
  -F model=whisper-1 \
  -F file=@recording.wav
# {"text":"Привет, как дела?"}
```

The full-JSON response, SSE `final` events, and job results also carry an
optional top-level `confidence` — the duration-weighted mean of
`words[].confidence` (an average of per-word softmax scores, not a calibrated
probability; omitted when there are no words).

### Which endpoint returns which fields

Use this table to pick the route for the field you need. `POST /v1/audio/transcriptions`
is a compatibility shim over the same recognizer: it accepts `model` and
**ignores** it (any string; the loaded head is used), and it **never** returns
speaker labels. A client that needs `speaker` calls native `POST /v1/transcribe`
or WebSocket, not the OpenAI route.

| You need | `POST /v1/transcribe` | `POST /v1/transcribe/stream` | `GET /v1/ws` | `POST /v1/audio/transcriptions` |
|---|---|---|---|---|
| Text | `text`. ITN and punctuation follow the server policy (per-request `punctuation` / `itn` overrides exist only here) | Each event's `text`, exactly `committed` + `tentative`. Partials stay raw; a `final` rewrites `text` | `partial` / `final` `text`, same commitment rules as SSE | `json`: `{"text"}` only. `text`: plain body. `verbose_json`: `text` plus the rows below. `srt` / `vtt`: captions |
| Word timings | Always `words[]` (`word`, `start`, `end`, `confidence`). `?word_timestamps=true` only adds a Markdown word table; it does not add or remove JSON `words` | Each event's `words[]`, same fields. No `word_timestamps` query | `words[]` on `partial` and `final` | Only `response_format=verbose_json` with `timestamp_granularities[]=word`. Each word is `word`, `start`, `end` — no `confidence`, no `speaker` |
| Segments | `?segments=true` adds `segments[]` (`start`, `end`, `text`, `words`, and `speaker` when a label exists). `segments[].text` is the raw words joined with spaces, **not** a copy of the post-processed top-level `text` | None. Events are utterance hypotheses, not grouped cues | None. `partial` / `final` are the utterance, not a `segments` array | `verbose_json` includes `segments` unless the client asks for words only. Whisper-shaped fields: `id`, `seek`, `start`, `end`, `text` (leading space, raw words), `tokens`, `temperature`, `avg_logprob`, `compression_ratio`, `no_speech_prob`. No `speaker` |
| Speaker labels | `?diarization=true` when a speaker model is loaded (`GET /v1/models` → `diarization: true`): integer `speaker` on each labeled word, and on `segments[]` if requested. The `diarization` object is **absent** on success. If labeling cannot run, the transcript is still HTTP 200, `speaker` is omitted, and a `diarization` object explains why. `?channels=split` labels `0` and `1` only on real two-channel audio; mono and dual-mono are mixed and omit `speaker`. Both modes together → `400 conflicting_modes` | Not available. No diarization query; words have no `speaker` | `{"type":"configure","diarization":true}` labels `words[].speaker` only when `ready.diarization` is true. Otherwise the flag is a no-op: no `speaker`, and no `diarization` notice. Early partials can omit `speaker` until a label exists | Never, in every `response_format`, including `verbose_json` and `stream=true` |
| Stream completion | One JSON body. Not a stream | The response ends after the last event. There is no `[DONE]`. A normal file ends on `type: final` with `committed` equal to `text` and `tentative: ""`. `truncated: true` is set only when shutdown cuts the stream, and is omitted otherwise. Events do not include `is_final`, `speech_final`, or `endpoint_reason` — `type` is the discriminator | Send `{"type":"stop"}`, wait for `final` (`is_final: true`, `speech_final: true`, `endpoint_reason`, usually `"stop"`), then close. `truncated: true` only on a session cap or shutdown | One HTTP body. With `stream=true` (only `json` or `text`): `transcript.text.delta` events, then `transcript.text.done`, then `data: [DONE]`. Deltas are append-only raw text. `transcript.text.done.text` is the post-processed transcript (the same string as non-streaming `text`) and is **not** always the concatenation of the deltas. No words and no speaker on the stream |

`GET /v1/jobs/{id}/result` (when `--enable-jobs` is on) returns the same JSON
object as `POST /v1/transcribe`, including `speaker` and the `diarization`
notice. It is not a fifth shape.

Checked on 2026-09-24 against a debug build of this tree (`gigastt --version`
prints 2.21.0; not a downloaded release tarball), bound to `127.0.0.1:9882`
with `--pool-size 1 --model-variant rnnt --execution-provider cpu` and the
INT8 models in `~/.gigastt/models`. The speaker model was loaded. Requests used
`crates/gigastt/tests/fixtures/golos_00.wav`. Field names matched this table,
including `speaker` on native diarized words and no `speaker` anywhere on
`/v1/audio/transcriptions`. The JSON examples below round times and
confidences; they show that response's shape, not a raw dump. WebSocket
`ready.version` was `1.2`.

#### Speaker labels

Check `GET /v1/models` (`diarization`) or WebSocket `ready.diarization` first.
This is the request that returns speaker integers when the speaker model is
loaded:

```sh
curl -X POST 'http://127.0.0.1:9876/v1/transcribe?diarization=true&segments=true' \
  -H 'Content-Type: application/octet-stream' --data-binary @recording.wav
```

Success omits the `diarization` key. `speaker` is a zero-based integer on each
labeled word and, with `segments=true`, on each segment. A one-speaker file is
still labeled — often every word is `0`, which is not the same as the field
being absent. Confidences below are rounded:

```json
{
  "text": "60000 тенге, сколько будет стоить?",
  "words": [
    {"word": "шестьдесят", "start": 0.52, "end": 1.04, "confidence": 0.93, "speaker": 0}
  ],
  "duration": 4.0,
  "confidence": 0.96,
  "segments": [
    {
      "start": 0.52,
      "end": 3.52,
      "text": "шестьдесят тысяч тенге сколько будет стоить",
      "speaker": 0,
      "words": [
        {"word": "шестьдесят", "start": 0.52, "end": 1.04, "confidence": 0.93, "speaker": 0}
      ]
    }
  ]
}
```

Top-level `text` may be rewritten by ITN and punctuation. `words[].word` and
`segments[].text` stay the raw decoder tokens.

When `diarization=true` was requested but speakers could not be labeled, the
transcript is still complete and `speaker` is omitted. The response adds:

```json
{
  "diarization": {
    "status": "unavailable",
    "reason": "no_speaker_model",
    "message": "diarization was requested but no speaker model is loaded"
  }
}
```

`reason` is `no_speaker_model`, `duration_ceiling` (also `input_seconds` and
`ceiling_seconds`), or `pipeline_error`. See the table under
[Query parameters](#query-parameters). Do not treat a missing `speaker` as
"one speaker" — look for this object.

WebSocket, and only when `ready.diarization` is true:

```json
{"type": "configure", "sample_rate": 16000, "diarization": true}
```

`words[].speaker` then appears on later partials and on the `final`. If
`ready.diarization` is false or omitted, the flag is ignored and no notice is
sent.

The OpenAI route cannot return speakers. `model` is accepted and ignored:

```sh
curl -X POST http://127.0.0.1:9876/v1/audio/transcriptions \
  -F model=whisper-1 \
  -F file=@recording.wav \
  -F response_format=verbose_json \
  -F language=ru \
  -F 'timestamp_granularities[]=word' \
  -F 'timestamp_granularities[]=segment'
```

```json
{
  "task": "transcribe",
  "language": "ru",
  "duration": 4.0,
  "text": "60000 тенге, сколько будет стоить?",
  "segments": [
    {
      "id": 0,
      "seek": 52,
      "start": 0.52,
      "end": 3.52,
      "text": " шестьдесят тысяч тенге сколько будет стоить",
      "tokens": [],
      "temperature": 0.0,
      "avg_logprob": -0.03,
      "compression_ratio": 1.0,
      "no_speech_prob": 0.0
    }
  ],
  "words": [
    {"word": "шестьдесят", "start": 0.52, "end": 1.04}
  ]
}
```

There is no `speaker` on `words[]` or `segments[]`. Default
`response_format=json` (or omitting it) is `{"text":"..."}` only.
`stream=true` ends with `transcript.text.done` and then `data: [DONE]`; that
stream is text-only as well.

If final tail decoding fails, native SSE emits any readable partial followed by
an `error` event and closes without a successful final for that tail. WebSocket
`stop` similarly sends a partial (if available), an existing `error` message,
and close code 1011. Runtime panics use `inference_panic`; ordinary inference
failures use `inference_error`. Already delivered text remains partial, not proof
that the entire input was decoded.

### OpenAI-compatible transcriptions

`POST /v1/audio/transcriptions` is a compatibility layer over the same
inference pipeline as `/v1/transcribe`, shaped for the
[OpenAI Audio Transcriptions API](https://developers.openai.com/api/reference/resources/audio/subresources/transcriptions/methods/create)
(llama-swap, Hermes Agent, OpenAI SDKs with a custom `base_url`).

For OpenClaw voice notes, see the [local audio integration guide](integrations/openclaw.md),
including audio-specific credentials, private-network settings, and verification.

| Input | Notes |
|---|---|
| `Content-Type` | `multipart/form-data` |
| `file` | Required. Audio bytes (same formats as `/v1/transcribe`) |
| `model` | Accepted for client compatibility; **ignored**. Pass any string (`whisper-1`, a local alias, or the real model id). |
| `response_format` | `json` (default) · `text` · `srt` · `vtt` · `verbose_json`. Unknown → `400 invalid_response_format`. |
| `language` | Accepted; echoed in `verbose_json` (default `ru`). Does not switch the loaded head. |
| `timestamp_granularities[]` | With `verbose_json`: `word` and/or `segment`. Default (neither set) = segments only. |
| `stream` | `true`/`false`. When true, SSE of OpenAI transcript events (only with `json`/`text`). |
| `prompt`, `temperature` | Accepted and ignored (SDK compatibility). |

| `response_format` | Body |
|---|---|
| `json` | `{"text":"..."}` only |
| `text` | plain text (`text/plain`) |
| `srt` / `vtt` | captions |
| `verbose_json` | Whisper-style: `task`, `language`, `duration`, `text`, optional `segments` / `words` |

Both file SSE endpoints require clients to keep reading the response. When an
output queue stays full for 30 seconds, the server cancels that transcription.
Shutdown or disconnect interrupts the wait immediately. Final/error events are
best effort on these paths; a stalled stream may close without them, and OpenAI
completion is not confirmed without `[DONE]`.

On decoding/inference failure, the OpenAI-compatible stream sends the gigastt
error extension `{"type":"error","code":"inference_error","message":"..."}`
(with the appropriate error code), then closes without `transcript.text.done`
or `[DONE]`. Previously emitted deltas remain readable but incomplete. This
error extension is specific to gigastt; clients must also treat a stream ending
without completion markers as incomplete.

**Streaming (`stream=true`).** Response is `text/event-stream`:

```
data: {"type":"transcript.text.delta","delta":"шестьдесят"}
data: {"type":"transcript.text.delta","delta":" тысяч тенге"}
data: {"type":"transcript.text.done","text":"60000 тенге, сколько будет стоить?"}
data: [DONE]
```

Deltas are append-only progressive text from the real chunked encoder path
(same pipeline as `/v1/transcribe/stream`) and stay on the raw hypothesis.
`transcript.text.done.text` is the post-processed transcript — the same string
as a non-streaming `text` — and is not always the concatenation of the deltas
(ITN or punctuation can rewrite the final). Read `done`, not the joined
deltas, when you need that string. The stream then ends with `data: [DONE]`.
Incompatible with `srt` / `vtt` / `verbose_json` → `400 invalid_stream_options`.
No event on this stream carries words or a speaker field.

```sh
# Default JSON
curl -X POST http://127.0.0.1:9876/v1/audio/transcriptions \
  -F model=whisper-1 -F file=@recording.wav
# {"text":"…"}

# Verbose with word + segment timestamps
curl -X POST http://127.0.0.1:9876/v1/audio/transcriptions \
  -F model=whisper-1 -F file=@recording.wav \
  -F response_format=verbose_json \
  -F language=ru \
  -F 'timestamp_granularities[]=word' \
  -F 'timestamp_granularities[]=segment'

# Plain text / SRT
curl -X POST http://127.0.0.1:9876/v1/audio/transcriptions \
  -F model=whisper-1 -F file=@recording.wav -F response_format=text
curl -X POST http://127.0.0.1:9876/v1/audio/transcriptions \
  -F model=whisper-1 -F file=@recording.wav -F response_format=srt
```

Point llama-swap / Hermes Agent `base_url` at `http://127.0.0.1:9876/v1`
(path suffix `/audio/transcriptions` is appended by the client). For
diarization, telephony codecs, or native export knobs use `POST /v1/transcribe`.

## Admin reload

`POST /v1/admin/reload` rebuilds the inference engine from the server's boot
recipe (model dir, pool sizes, punctuation / ITN / VAD / hotwords), **swaps**
the live `Arc<Engine>`, then warms the new engine. In-flight requests keep the
engine they started with; a failed rebuild leaves the previous model serving.

**RAM:** reload builds a second engine. The 305 MiB encoder mapping is shared;
ORT arenas and decoder state are not. Peak after mmap is **unmeasured** — do
not quote the copy-era +536 MiB figure. Soft mode: `POST /v1/admin/reload?soft=true`
waits up to ~5 s for the old engine to drain before warming (`soft` /
`soft_drained` in the JSON body). On edge hosts keep headroom or restart.
Operator notes: [runbook — Admin reload headroom](runbook.md#admin-reload-headroom).

**Security:** the handler accepts **loopback peers only** (`403 loopback_only`
otherwise), even when `--bind-all` or `--cors-allow-any` is enabled. Concurrent
reloads return `409 reload_in_progress`. Thin/test entry points without a
rebuild recipe return `503 reload_unsupported`.

```sh
curl -X POST http://127.0.0.1:9876/v1/admin/reload
# edge: curl -X POST 'http://127.0.0.1:9876/v1/admin/reload?soft=true'
# {"reloaded":true,"variant":"rnnt","encoder":"int8"}
```

| Status | Code | Meaning |
|---|---|---|
| 200 | — | Engine rebuilt and swapped (`reloaded`, `variant`, `encoder`) |
| 403 | `loopback_only` | Caller is not on a loopback address |
| 409 | `reload_in_progress` | Another reload is already running |
| 503 | `reload_unsupported` | This process has no reload recipe |
| 503 | `reload_failed` | Build or warmup failed; previous engine still serving |

## Asynchronous jobs

For long files or batch ingestion, `POST /v1/jobs` enqueues a transcription job
and returns immediately with a `job_id`:

```sh
curl -X POST http://127.0.0.1:9876/v1/jobs \
  -H "Content-Type: application/octet-stream" --data-binary @recording.wav
# {"job_id":"...","status":"queued","created_at":1712700000.5}
```

The endpoint is disabled by default. Enable it with `--enable-jobs` or
`GIGASTT_ENABLE_JOBS=1`. When disabled, all `/v1/jobs` paths return `404`.
Jobs are in-memory: a cancel or a restart does not resume the upload.
Measured limits and the client recipe are in
[long recordings](long-recordings.md).
The default-off server option `--jobs-file-zero-context` is limited to ordinary
mono-routing jobs; its restrictions, fallback and cancellation behavior are
described in [experimental jobs zero context](long-recordings.md#experimental-jobs-zero-context).

Poll for status:

```sh
curl http://127.0.0.1:9876/v1/jobs/{job_id}
# {"job_id":"...","status":"processing","processed_seconds":12.5,"percent":42}
```

For split-channel jobs, `processed_seconds` averages completed sample work
across the channels, and `percent` is bounded by 100. If the container does not
provide a duration, processed time still advances but `percent` remains 0 while
the job is running because the total is unknown.

Fetch the result once `status` is `done`:

```sh
curl http://127.0.0.1:9876/v1/jobs/{job_id}/result
# {"text":"Привет, как дела?", ...}
```

Cancel a queued or processing job:

```sh
curl -X DELETE http://127.0.0.1:9876/v1/jobs/{job_id}
```

Cancellation keeps provisional text readable in the optional `partial` field
of `GET /v1/jobs/{job_id}`. It has the existing transcript-segment shape
(`text`, `words`, `is_final: false`, `timestamp`, optional `confidence`).
The field appears once a decode has published a snapshot and remains available
after cancellation or failure, until the job expires. It may advance once more
as the interrupted decode returns. The status stays `cancelled` after DELETE;
an inference timeout or shutdown during execution produces `failed` and is not
retried. `/result` still requires `done` and returns 409 for an interrupted job.

The core polls cancellation between RNN-T tokens and CTC frames, including CTC
beam search. A native encoder call already in progress must finish first.
Partials are provisional raw recognition: their last word can be incomplete,
and final punctuation, ITN, and offline diarization may not have run.

Subscribe to SSE events:

```sh
curl http://127.0.0.1:9876/v1/jobs/{job_id}/events
# data: {"type":"progress","percent":42,"processed_seconds":12.5}
# data: {"type":"done"}
```

Progress events are best-effort estimates. Each subscription's application
queue buffers at most eight progress events, plus one reserved terminal event;
new progress events are dropped while that reader's backlog is full. A slow
reader does not delay the job or other readers. A connected, still-subscribed
reader receives the
terminal event (`done`, `failed`, or `cancelled`) and its stream then ends.
Use `GET /v1/jobs/{id}` for the current status even if progress events were
skipped. There are at most 32 listeners per job; at that cap, a new
subscription evicts the oldest listener.

Job submission accepts the same query parameters as `POST /v1/transcribe`
(`format`, `word_timestamps`, `segments`, `channels`, `diarization`,
`punctuation`, `itn`, `vad`). The result is rendered in the requested format
when `/v1/jobs/{id}/result` is called.

Queue behavior is controlled by:

- `--batch-pool-size` (default 0, clamped to at least 1 when jobs are enabled) —
  triplet slots reserved for batch/job work so long files do not starve
  real-time WebSocket or synchronous REST sessions.
- `--jobs-ttl-secs` (default 3600) — how long finished/failed/cancelled jobs are
  kept before eviction.
- `--jobs-max` (default 100) — maximum number of jobs kept in memory; when full,
  `POST /v1/jobs` returns `429 queue_full` with `Retry-After`.
- `--jobs-retry` (default 3) — maximum retry attempts after a worker panic.
  Cancellation and inference timeout are never retried.

The default `rnnt` head emits bare lowercase; punctuation, casing, and Russian ITN are
applied per server configuration (`--punctuation` / `--itn`). The `e2e_rnnt` head bakes
them in.

### Query parameters

`/v1/transcribe` accepts the following query parameters:

- `channels` (optional, string) — use `split` to transcribe the left and right channels
  as separate speakers (integer labels `0` and `1`). Defaults to mono mix.
- `diarization` (optional, boolean) — set to `true` to request polyvoice speaker
  diarization. The mutual-exclusion check with `channels=split` treats `diarization=true`
  as an explicit request; returns `400` with code `conflicting_modes` if both are set.
  Actual diarization output requires the speaker-encoder model to be loaded on the
  server (provisioned by `gigastt download` unless `--skip-diarization` is set;
  loading for recognition is lazy).

Per-request overrides of the boot defaults (all optional; absent means "use the
server default", so a request that sets none is byte-identical to before these
existed). They are validated *before* a pool session is checked out, so an
impossible combination fails fast instead of holding a triplet:

- `punctuation` (boolean) — turn punctuation restoration on/off for this request.
  `409 punctuation_not_available` if the server has no punctuation model.
- `itn` (boolean) — turn inverse text normalization on/off for this request.
- `vad` (boolean) — turn the VAD file path on/off for this request.
  `409 vad_not_loaded` if the server was started without `--vad`.
- `hotwords` (string) — comma-separated phrases to bias the decoder toward.
  `400 too_many_hotwords` above 64 phrases, `400 hotword_phrase_too_long` above
  64 characters in one phrase. The `rnnt` and `e2e_rnnt` heads bias their greedy
  transducer decode directly; the `ml_ctc` / `ml_ctc_large` heads switch to a
  prefix beam search when a glossary is present, since a per-frame argmax has no
  continuation to steer. Without hotwords those heads decode greedily exactly as
  before.
- `hotwords_boost` (number) — strength of that bias.
- `variant` (string) — forward-compatibility guard naming the expected recognition
  head. A single-variant engine cannot switch, so any value other than the loaded
  head (including an unknown token) returns `409 variant_not_loaded`.

When `diarization=true` was requested but speakers could **not** be labeled, the
response carries an additive `diarization` object explaining why, instead of a
200 with silently empty speaker fields. It is absent when diarization was not
requested or succeeded, so clients that never ask see the exact same shape. The
same object appears on `GET /v1/jobs/{id}/result`.

```json
{
  "text": "…", "words": [...], "duration": 4.0,
  "diarization": {
    "status": "unavailable",
    "reason": "no_speaker_model",
    "message": "diarization was requested but no speaker model is loaded"
  }
}
```

| `reason` | When |
|---|---|
| `no_speaker_model` | No speaker-encoder model is loaded, or the build lacks the `diarization` feature |
| `duration_ceiling` | The clusterer refused the input; `input_seconds` and `ceiling_seconds` carry the clusterer's own numbers. Not reachable with the shipped defaults: diarization runs on the whole-buffer path, which refuses anything over ~30 minutes with `413 audio_too_long` long before the clusterer's own 1-hour limit applies |
| `pipeline_error` | Diarization was attempted and failed for another reason (logged server-side) |

The transcript itself is complete in every case — only the speaker labels are
missing. Live WebSocket sessions do not carry this notice: `ready` advertises
`diarization` as a server capability before any audio is sent, and a `configure`
requesting an unavailable capability is a graceful no-op there.

When either channel split or diarization produces speaker labels, each word object
includes a `speaker` integer (zero-based `Option<u32>`); the `srt`/`vtt` exports
render a speaker change as a `[SPEAKER_0]`-style prefix on the cue:

```json
{
  "text": "привет да как дела",
  "words": [
    {"word": "привет", "start": 0.0, "end": 0.4, "confidence": 0.95, "speaker": 0},
    {"word": "да", "start": 0.5, "end": 0.8, "confidence": 0.91, "speaker": 1},
    {"word": "как", "start": 1.0, "end": 1.3, "confidence": 0.93, "speaker": 0},
    {"word": "дела", "start": 1.4, "end": 1.8, "confidence": 0.94, "speaker": 1}
  ],
  "duration": 2.0
}
```

- `segments` (optional, boolean) — set to `true` to add a `segments` array to the
  default JSON response. Segments are grouped from word timestamps by pause
  (≈0.9 s), sentence-ending punctuation (`.`, `!`, `?`), speaker change, or a
  maximum segment length of ≈30 s. Each segment carries `start`, `end`, `text`,
  `words`, and an optional `speaker` when channel split or diarization is active.
  `segments[].text` is those raw `words[].word` values joined with spaces. It is
  not the post-processed top-level `text` (ITN and punctuation rewrite only the
  joined transcript). With `format=md`, `segments=true` switches Markdown output
  to `### [mm:ss]` section headers instead of a single flat transcript blob.
- `codec` (optional, string) — declare a raw headerless telephony stream instead
  of a container: `pcmu` (alias `ulaw`), `pcma` (alias `alaw`), or `g722`. See
  "Audio formats and telephony codecs" below.
- `sample_rate` (optional, integer, Hz) — mandatory when `codec` is set
  (typical telephony: `8000`). G.722 always decodes to its native 16 kHz; both
  `8000` (the SDP clock-rate convention) and `16000` are accepted for it.

```sh
# JSON with word timestamps and grouped segments
curl -X POST "http://127.0.0.1:9876/v1/transcribe?segments=true&word_timestamps=true" \
  -H "Content-Type: application/octet-stream" --data-binary @recording.wav
# {
#   "text": "Привет. Как дела?",
#   "words": [...],
#   "segments": [
#     {"start": 0.0, "end": 0.9, "text": "привет", "words": [...]},
#     {"start": 1.6, "end": 2.8, "text": "как дела", "words": [...]}
#   ],
#   "duration": 3.5
# }

# Markdown with segment headers
curl -X POST "http://127.0.0.1:9876/v1/transcribe?format=md&segments=true" \
  -H "Content-Type: application/octet-stream" --data-binary @recording.wav
# ---
# duration: 3.5
# language: ru
# speakers: 0
# ---
#
# ### [00:00]
#
# Привет.
#
# ### [00:01]
#
# Как дела?
```

### Audio formats and telephony codecs

The container is sniffed from the upload bytes — `Content-Type` is ignored.
This applies to every file-transcription endpoint (`/v1/transcribe`,
`/v1/transcribe/stream`, `/v1/jobs`):

| Input | Decoder |
|---|---|
| WAV (PCM 8–32 bit, IEEE float, RF64/BW64/RIFX/Wave64, MS/IMA ADPCM) | ryf |
| WAV with G.711 A-law / μ-law (8 kHz typical) | ryf |
| WAV with G.722 ADPCM (tags `0x0064`, `0x0065`, `0x028F`) | ryf |
| WAV with G.726 ADPCM (tag `0x0045`, mono 8 kHz, 16/24/32/40 kbit/s) | ryf |
| WAV with GSM 06.10 (wav49 / tag `0x0031`) | ryf |
| MP3, non-AAC MP4, OGG/Vorbis, FLAC | symphonia |
| ADTS, LATM/LOAS, M4A, bounded fragmented MP4 (AAC-LC, HE-AAC, AAC-LD) | syom 0.10.3 |
| AAC in supported Matroska (explicit AudioSpecificConfig or legacy mono/stereo LC CodecID) | strict Unlace demux + syom |
| OGG/Opus, `.opus` (Telegram voice) | built-in fallback (`opura`, pure Rust) |
| Supported WebM/Opus, Matroska/Opus (browser `MediaRecorder`) | strict Unlace demux + Opura; see [compatibility build](unlace.md) |
| Raw headerless `.ulaw` / `.alaw` / `.g722` | ryf — requires `?codec=` |

**Opus notes**

- **OGG/Opus and `.opus`** (Telegram voice notes) decode at their native 48 kHz
  and are resampled to the model's 16 kHz; stereo is mixed to mono. Multistream
  (>2 channel) OGG/Opus is not supported.
- **WebM/Opus** is what a browser's `MediaRecorder` produces — it offers the page
  no other container — so supported `audio/webm;codecs=opus` uploads directly,
  including compatible live forms whose Segment and Clusters carry no declared size.
  Conflicting timing metadata may now be rejected; see the compatibility build. The
  container is Matroska, so an `.mkv` holding audio this build can decode works
  too; video tracks are ignored.

**Telephony notes**

- **G.711 A-law / μ-law in WAV** decode natively; a 8 kHz file is resampled to
  the model's 16 kHz.
- **G.722 in WAV** (what Asterisk, Cisco, and Teams-player exports write —
  format tag `0x0064`, mmreg `0x0065`, ffmpeg writes `0x028F`) decodes to its
  native 16 kHz. The shared tag `0x0064` is accepted as G.722 only when
  the header declares 8000 bytes/second per channel; other byte rates are
  ambiguous with G.726 and are rejected instead of guessing the codec.
- **G.726 in WAV** uses tag `0x0045` with AAL2 packing, mono 8 kHz and
  16/24/32/40 kbit/s. Audio is resampled to 16 kHz. Headerless G.726 and
  explicit codec overrides for ambiguous tag `0x0064` are not exposed.
- **GSM 06.10 in WAV** (Asterisk wav49, tag `0x0031`) decodes natively; 8 kHz
  is resampled to 16 kHz. Headerless GSM is not a `?codec=` option.
- **Headerless streams** (RTP dumps, Asterisk Monitor raw) carry no container
  to sniff, so the codec must be declared explicitly on `/v1/transcribe`:

```sh
curl -X POST "http://127.0.0.1:9876/v1/transcribe?codec=pcmu&sample_rate=8000" \
  -H "Content-Type: application/octet-stream" --data-binary @call.ulaw

curl -X POST "http://127.0.0.1:9876/v1/transcribe?codec=g722&sample_rate=8000" \
  -H "Content-Type: application/octet-stream" --data-binary @call.g722
```

A raw stream posted **without** `codec` is rejected with `422` (code
`invalid_audio` or `transcription_error`, depending on which stage rejects
it), exactly as before. The CLI mirrors this with
`gigastt transcribe call.ulaw --codec pcmu --sample-rate 8000`.

### Export formats

`/v1/transcribe` supports alternative output formats via the `format` query
parameter:

| Format | Query value | Content-Type | Notes |
|---|---|---|---|
| JSON (default) | `json` | `application/json` | Same response as before |
| Plain text | `txt` | `text/plain` | Transcript text only |
| SubRip | `srt` | `application/x-subrip` | Speaker-aware cues |
| WebVTT | `vtt` | `text/vtt` | Speaker-aware cues |
| Markdown | `md` | `text/markdown` | YAML frontmatter + transcript |

```sh
# SubRip subtitles
curl -X POST "http://127.0.0.1:9876/v1/transcribe?format=srt" \
  -H "Content-Type: application/octet-stream" --data-binary @recording.wav

# Markdown with word timings
curl -X POST "http://127.0.0.1:9876/v1/transcribe?format=md&word_timestamps=true" \
  -H "Content-Type: application/octet-stream" --data-binary @recording.wav

# Force download as attachment
curl -X POST "http://127.0.0.1:9876/v1/transcribe?format=vtt&download=recording.vtt" \
  -H "Content-Type: application/octet-stream" --data-binary @recording.wav
```

Optional formatter controls:

- `max_chars_per_line` — subtitle line length limit (default 80, 0 = unlimited)
- `max_words_per_line` — subtitle word count limit (default 14, 0 = unlimited)
- `word_timestamps` — include per-word table in Markdown (default false)

### Long recordings — send the whole file

gigastt chunks long audio **internally** (overlapping windows, de-duplicated and
stitched with monotonic timestamps), so you do **not** need to pre-segment with
ffmpeg. POST the whole recording and let the server return real, media-relative
timestamps — every `word` in the JSON response carries `start`/`end` in seconds,
and the `srt`/`vtt`/`md` exports key off those, so there's no need to fabricate
per-chunk offsets client-side.

```sh
# One long recording → Markdown transcript with real per-word timings
curl -X POST "http://127.0.0.1:9876/v1/transcribe?format=md&word_timestamps=true" \
  --data-binary @meeting.m4a -o meeting.md
```

Content-Type is ignored — the container format (WAV/MP3/M4A/OGG/FLAC) is sniffed
from the bytes, so `--data-binary @file` is enough; multipart form uploads are
not accepted. There is no default duration limit — the file decodes and
transcribes in bounded overlapping windows, so peak memory stays roughly
constant regardless of length, and a multi-hour recording transcribes fine.
The remaining practical ceiling is the upload body limit (`--body-limit-bytes`,
default 50 MiB ≈ 27 min of 16 kHz mono WAV); raise it for larger single files.

Operators who want an explicit duration limit can start the server with
`--max-audio-secs <N>` (env `GIGASTT_MAX_AUDIO_SECS`, default `0` = unlimited);
audio longer than `N` seconds is rejected with `413 Payload Too Large` and code
`audio_too_long` before any inference runs. `?vad=true` streams too — the VAD
runs causally inside the window loop — so it carries no ceiling of its own,
OGG/Opus uploads stream packet-wise like every other container,
`POST /v1/transcribe/stream` (SSE) decodes on demand as it emits, and
`?channels=split` streams as well: the stereo-vs-dual-mono decision is made in
one pass and each channel is then decoded in windows — except on a VAD-enabled
server, where it keeps the whole-buffer path. Speaker diarization and the
raw telephony codecs still hold the whole decoded buffer in memory, so
those paths always enforce a fixed
~30-minute safety ceiling regardless of `--max-audio-secs`, returning the same
`audio_too_long` code. A batch worker should gate on `GET /ready` (not just
`/health`) so it backs off on `503` pool saturation instead of failing
mid-job.

### Error responses

| HTTP | Code | When |
|---|---|---|
| 400 | `empty_body` | Request body is empty |
| 400 | `invalid_format` | Unsupported `format` query value |
| 400 | `unsupported_codec` | Unknown `codec` query value (supported: `pcmu`, `pcma`, `g722`) |
| 400 | `invalid_sample_rate` | `sample_rate` missing with `codec`, or outside the accepted range |
| 400 | `conflicting_modes` | Both `channels=split` and `diarization=true` were requested |
| 404 | — (no JSON body) | `/v1/jobs/*` routes are not registered when `--enable-jobs` is off |
| 404 | `job_not_found` | Unknown or expired job id |
| 409 | `job_not_finished` | `GET /v1/jobs/{id}/result` called before the job is done |
| 409 | `job_not_cancellable` | `DELETE /v1/jobs/{id}` called on a terminal job |
| 409 | `variant_not_loaded` | `?variant=` names a head this engine does not have loaded |
| 409 | `vad_not_loaded` | `?vad=true` but the server was started without `--vad` |
| 409 | `punctuation_not_available` | `?punctuation=true` but no punctuation model is loaded |
| 400 | `too_many_hotwords` | More than 64 phrases in `?hotwords=` |
| 400 | `hotword_phrase_too_long` | A `?hotwords=` phrase exceeds 64 characters |
| 413 | `payload_too_large` | Body exceeds `--body-limit-bytes` (default 50 MiB). A `Content-Length` already over the cap is rejected by the body-limit layer as plain text (`length limit exceeded`) before that JSON code |
| 413 | `audio_too_long` | Audio exceeds `--max-audio-secs` (opt-in, env `GIGASTT_MAX_AUDIO_SECS`, default unlimited), or a whole-buffer path (diarization/`channels=split`/telephony) hit its ~30-minute safety ceiling |
| 422 | `invalid_audio` | Audio could not be decoded (unsupported/corrupt format) |
| 422 | `transcription_error` | Audio decoded but inference failed |
| 429 | `queue_full` | In-memory job store is full; `Retry-After` header included |
| 429 | `rate_limited` | Per-IP token bucket exhausted; `Retry-After` header included |
| 503 | `upload_busy` | Active upload limit reached before body collection; `Retry-After` + `retry_after_ms`; see [upload budgets](long-recordings.md#aggregate-upload-admission) |
| 503 | `timeout` | All inference sessions busy; `Retry-After` + `retry_after_ms` |
| 503 | `pool_closed` | Server is shutting down, pool closed to new checkouts |
| 503 | `cancelled` | The run was aborted cooperatively — client disconnect, `DELETE /v1/jobs/{id}`, or shutdown |
| 504 | `inference_timeout` | A single run exceeded `--inference-timeout-secs` (default 600). No `Retry-After`: the slot was free, the run itself timed out, so retrying the same payload would time out again |

REST `cancelled` and `inference_timeout` errors include an optional `partial`
transcript segment when one was available at response time. The HTTP status
and `code` still indicate failure. On WebSocket, an interrupted decode sends
the last available existing `partial` message before the error and close;
shutdown and session-limit paths also preserve their terminal `final` envelope.
Keep the text already received when handling these errors. A disconnected
socket cannot receive a final snapshot.

```
HTTP/1.1 503 Service Unavailable
Retry-After: 30

{"error":"Server busy, try again later","code":"timeout","retry_after_ms":30000}
```

## Client libraries

Ready-to-use WebSocket clients live in [`examples/`](../examples/):

```sh
pip install websockets && python examples/python_client.py recording.wav   # Python
bun examples/bun_client.ts recording.wav                                    # Bun / TypeScript
go run examples/go_client.go recording.wav                                  # Go (gorilla/websocket)
kotlinc examples/KotlinClient.kt -include-runtime -d client.jar && java -jar client.jar recording.wav  # Kotlin
```


### Decoder blank-run endpoint duration

Without VAD, auto mode uses `serve --endpoint-silence-ms 1000` (environment:
`GIGASTT_ENDPOINT_SILENCE_MS`) or a per-session configure before any audio:

```json
{"type":"configure","sample_rate":16000,"endpoint_silence_ms":1000}
```

The default remains 600 ms. This counts consecutive decoder blank frames, not
measured acoustic silence. Values 40–2000 ms are supported and rounded upward
to 40 ms encoder frames (1500 means 1520 ms). The server checks the result at
its decode stride, so this is not an exact wall-clock response deadline.
A new token after an internal pause clears the endpoint signal for that window.
Repeated configure messages preserve the setting when omitted, including when
diarization configuration recreates the stream state. Out-of-range values reject
that configure message before applying any of its fields.

Increasing the threshold tolerates longer pauses at the cost of later finals;
it does not guarantee that blank runs coincide with silence or fix recognition
errors. The bound stays below the minimum streaming window cap. For longer
pauses use VAD with `min_silence_ms`, or manual endpointing and explicit `stop`.
The new field has no effect with VAD, assistant/manual mode, CTC heads (which do
not use the RNN-T blank-run endpoint), or file transcription. `stop` still flushes
immediately. An automatic final ends an utterance without closing the WebSocket; explicit
`stop` finishes the session.


## Explicit v4 full-context file profile

An explicitly configured GNU Linux x86-64 `v4-mkl` server may instead load
a pinned v4 RNNT or [CTC](v4-ctc-pack.md) FP32 local pack. This does not change ordinary v3 behavior.
See [CLI selection](cli.md#explicit-v4-full-context-file-profile) and
[verified pack/runtime requirements](v4-pack-validation.md).

- `GET /v1/models` lists exactly the active style with ID
  `gigaam-v4-{rnnt|ctc}-{raw|e2e}-fp32`, and reports
  family `gigaam_v4`, the loaded head and style, precision `fp32`, CPU provider,
  mode `full_context`, one request slot, `streaming: false` and the audio limit.
- `POST /v1/transcribe` accepts supported audio files and uses the same
  JSON/export envelope as v3. The complete text and literal word groups
  come from the selected v4 style; word confidence and duration follow the
  [RNNT](v4-pack-validation.md#explicit-experimental-core-cpu-engine) or
  [CTC](v4-ctc-pack.md#output-contract) core contract.
  Optional query selectors `model_family`, `model_head`, `transcript_style`,
  `model_precision` and `variant` must match the loaded profile (the latter
  uses its full model ID). They never switch models. A conflicting selector
  returns 409 `variant_not_loaded`. The new v4 selector keys and the
  `gigaam-v4-` model-ID namespace are reserved: sending them to a legacy
  server also returns 409, rather than silently producing v3 text.
- `POST /v1/transcribe/stream` is file SSE, **one final** transcript event
  followed by EOF, with no false partials or native streaming claim.
  Cancellation, inference timeout and errors do not return a partial
  transcript.
- `POST /v1/audio/transcriptions` requires the exact loaded model ID in
  multipart `model`; supports `json`, `text`, `srt`, and `vtt`.
  Language, prompt, sampling options, verbose Whisper metadata and
  OpenAI streaming are not supported. Use native REST or final-only file SSE
  for word-level metadata.
- With jobs enabled, submission, status, result, events and cancellation
  use the existing `/v1/jobs` contract. File jobs have no native preview,
  guessed progress or automatic retries; the finished result is the same
  full-context transcript. A cancelled job cannot publish a result.
- `GET /v1/ws` rejects streaming with 409 `streaming_unsupported`;
  `POST /v1/admin/reload` rejects hot reload.

The ordinary full-context maximum is 30 seconds of decoded audio (or the
lower operator limit). Longer inputs fail with `audio_too_long`. V4 does not
support raw headerless telephony, split-speaker channels, extra
punctuation/ITN, hotwords, per-request VAD, language hints or
diarization. Unsupported options return 400 `unsupported_v4_option`.
The same origin, rate, body-size, upload-admission and request-ID middleware
protects the routes. Cancellation/timeout retains the single native request
slot until the blocking operation actually finishes; no native preemption
is promised. Graceful drain observes its configured deadline, but the CLI
runtime may remain alive until already-running native blocking work returns.

### v4 HTTP metrics

All explicit v4 server families can opt in with `--metrics`. Scrape
`GET /metrics` on the separate loopback listener (`--metrics-listen`,
default `127.0.0.1:9090`). The primary API does not serve telemetry.
The listener is disabled by default and startup fails if the enabled listener
cannot bind. A non-loopback metrics address is rejected.

The exposed families are:

- `gigastt_http_requests_total`, labeled by method, bounded route path and
  response status (including rate-limited responses).
- `gigastt_http_request_duration_seconds`, labeled by method and bounded
  route path. Durations end when the HTTP handler produces its response,
  including a file SSE response or WebSocket upgrade.
- `gigastt_rate_limit_rejections_total`, counting requests rejected by the
  configured rate limiter.

Unknown paths and extension HTTP methods collapse to the `other` label.
HTTP duration excludes the lifetime of an SSE stream or upgraded WebSocket.
Scrapes themselves do not contribute to the primary API metrics.

When a native streaming pack is configured, the listener also exposes
`gigastt_ws_active_connections`. This gauge starts at zero and counts upgraded
native WebSocket connections until their handlers exit, including connections
waiting for a session slot. Rejected handshakes do not contribute. A connection
that has ended is released from the count even if its native inference worker
is still finishing. File-only servers omit this gauge. The v4 metrics profile
does not expose legacy pool or inference duration/timeout families.

### Optional GigaAM VAD for raw RNNT server files

An operator can load the verified local [GigaAM VAD sidecar](v4-gigaam-vad.md)
with `serve --v4-file-vad-model` on the explicit raw bilingual v4 RNNT FP32
profile. REST, final-only file SSE, OpenAI-compatible files and enabled jobs
use the sidecar before recognition. The source cap is 120 seconds or a lower
positive server limit. `--max-audio-secs 0` selects the 120-second profile
cap, and values above it are rejected at startup. Each speech region uses
full-context inference within the existing 30-second segment cap. Word times
refer to the original source. Duration fields, where present, include pauses.
A speech-free input can produce an empty transcript.

`GET /health` and `GET /v1/models` include an optional `file_vad` object when
enabled, with `type` set to `gigaam` and `max_audio_seconds` set to the
effective source limit. The model ID stays `gigaam-v4-rnnt-raw-fp32`.
`mode: full_context` refers to recognition within each segment. Omit
per-request `vad` options, including `vad=false`. The operator selects the
sidecar for the listener. Upload, queue, cancellation and timeout controls
apply through all file stages. A separately configured native WebSocket uses
its own streaming pack.


### Explicit Multilingual-v2 full-context file profile

The [Multilingual-v2 profile](multilingual-v2.md) retains the v4 file response
shapes but uses family `gigaam_multilingual_v2` and model IDs
`gigaam-multilingual-v2-rnnt-raw-fp32` or `gigaam-multilingual-v2-rnnt-e2e-fp32`.
It reports vocabulary sizes 2027/4027, including blank. REST, final-only
file SSE, and job submissions accept an optional `language_hint` query;
invalid tags return 400 `invalid_language_hint` before audio decoding.
Omission uses the server's configured hint, or `auto`. A queued job keeps
its validated submission hint even while other requests use different ones.
The OpenAI-compatible route uses the configured server hint and rejects
per-request language fields. This option does not report detected language.

Without a separate same-family streaming pack, WebSocket remains unsupported.
No reload, hotwords, beam search, alternate model fallback or automatically
chunked long files are provided. See [native conditioned streaming](multilingual-v2.md#native-conditioned-streaming)
for the explicitly selected 1.5 WebSocket dialect and language-hint contract.
