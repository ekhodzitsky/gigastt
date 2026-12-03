# gigastt-node

Node.js binding for [gigastt](https://github.com/ekhodzitsky/gigastt) — on-device Russian speech-to-text (**GigaAM v3**) — built with [napi-rs](https://napi.rs).

Wraps the synchronous `gigastt-core` engine: models are **side-loaded** (no HTTP download) and inference runs on a libuv worker thread via napi's `AsyncTask`, so transcription and stream operations return **Promises**. The `Engine` constructor
loads models synchronously and can block the calling thread; initialize it before
interactive work or inside an application worker. Errors are thrown JS `Error`s and objects are garbage-collected (no manual free). onnxruntime is statically linked, so the `.node` addon is self-contained. `package.json` `engines.node` is `>=18` (napi); the separate `@gigastt/client` WS SDK requires **Node ≥ 20**.

## In-process (this package) vs sidecar server

This package embeds the engine **inside your Node/Electron process** — desktop JS
with no sidecar. The alternative is shipping `gigastt serve` next to your app and
talking to it over WebSocket/REST. Pick consciously:

| | In-process (`npm install gigastt`) | Sidecar (`gigastt serve` + WS/REST client) |
|---|---|---|
| Deployment | Single `npm install` — one prebuilt binary fetched by postinstall | Binary discovery on the user's machine, spawn, supervision, port selection |
| Interface | Plain JS calls; errors are thrown `Error`s | Wire protocol over a loopback port (`/v1/ws`, REST, SSE) |
| Versioning | App and engine are one artifact, shipped together | App must gate on the discovered server's version |
| Memory | Model + pool live in your app's process; measure RSS/peak memory with your exact model and pool | Model lives in the separate server process |
| Concurrency | One engine/pool instance per app process | One server shared by several apps/clients |
| Failure isolation | An engine crash takes the app down (and vice versa) | Server crashes are isolated; the app survives and can restart it |
| Upgrades | Redeploy the app | Upgrade the server independently of any client |

Rule of thumb: a desktop app that owns its whole audio pipeline (an Electron
recorder, a dictation tool) is simplest in-process; a setup shared by several
clients, or one that must survive engine crashes, belongs behind the sidecar.
For Electron, construct the `Engine` in the **main process** and keep one
`Stream` per audio channel — see [`examples/electron_main.mjs`](../../examples/electron_main.mjs).

## API

| Type | Members |
|---|---|
| `Engine` | `new Engine(modelDir, poolSize?)` · `transcribeFile(path): Promise<Transcript>` |
| `Stream` | `new Stream(engine)` · `processChunk(pcm16, sampleRate): Promise<TranscriptSegment[]>` · `flush(): Promise<TranscriptSegment[]>` |
| objects | `Transcript { text, words, durationS }` · `TranscriptSegment { text, words, isFinal }` · `Word { text, startS, endS, confidence, speaker? }` |

`processChunk` takes little-endian mono PCM16 (`Uint8Array`/`Buffer`) and resamples to 16 kHz internally. Await each `processChunk` before sending the next chunk to preserve ordering.

Errors are thrown JS `Error`s whose message is prefixed with a stable code — `ModelNotFound`, `InvalidAudio`, `PoolExhausted`, `Inference` — matching the C-ABI / UniFFI contract across bindings.

## Quickstart

```js
const { Engine } = require('gigastt');

const engine = new Engine('/path/to/gigastt/models'); // side-loaded model dir
const t = await engine.transcribeFile('recording.wav');
console.log(t.text);
for (const w of t.words) console.log(w.text, w.startS, w.endS, w.confidence);

// streaming
const { Stream } = require('gigastt');
const s = new Stream(engine);
for (const seg of await s.processChunk(pcm16, 16000)) console.log(seg.text);
console.log((await s.flush()).map((seg) => seg.text));
```

## Building locally

```sh
cd crates/gigastt-node
npm install                 # installs @napi-rs/cli
npm run build               # napi build --platform --release -> index.js + index.d.ts + *.node
GIGASTT_MODEL_DIR=~/.gigastt/models npm run smoke   # transcribes the golos_00.wav fixture
```

The smoke test also checks concurrent calls, typed failures, event-loop progress,
and native engine lifetime after JavaScript releases its reference and runs GC.
`npm run benchmark --silent` runs the same checks with 21 warmed serial and
concurrent rounds and emits JSON with latency, RSS, output and binary/fixture
hashes. It uses two pool slots. `loadMs` is a single descriptive startup sample,
not a statistically qualified cold-load comparison.

For a dependency update, build both revisions with the same compiler and release
settings, then set `GIGASTT_TEST_ADDON` to each absolute `.node` path to exercise
both with this same harness. Keep the same model files and hardware, alternate
fresh-process base/candidate runs, and retain all measurements and model hashes.
Compare complete transcripts, word timings and streamed segments as well as
latency and memory; see [dependency acceptance](../../docs/performance-regressions.md).
These model-backed commands remain manual and do not enable automatic CI.

`npm run build` produces the native `gigastt.<platform>.node` addon (git-ignored); `loader.js`, `install.js`, and `gigastt.d.ts` are the committed, published package files.

## Performance note

Inference runs on libuv's worker threadpool (default 4 threads, shared with Node's `fs`/`crypto`). For `N` concurrent transcriptions set `UV_THREADPOOL_SIZE >= N` and construct the `Engine` with a matching `poolSize`.

## Packaging

**Single npm package.** `gigastt` is one JS-only package (`loader.js` + `install.js` + `gigastt.d.ts`) — no per-platform sub-packages. On `npm install gigastt`, the postinstall (`install.js`) downloads exactly **one** native binary — the `gigastt.<platform>.node` matching the install platform — from the `node-v<version>` GitHub release, so only the matching platform artifact is fetched (size varies by release). `loader.js` then loads it. onnxruntime is statically linked into each `.node`, so there is no native dylib to locate (no `LD_LIBRARY_PATH`/`DYLD_LIBRARY_PATH`).

Supported prebuilt platforms: `darwin-arm64`, `linux-x64-gnu`, `linux-arm64-gnu`, `win32-x64-msvc` (Intel macOS omitted — ort ships no onnxruntime for it). The binaries are built per native runner and attached to the `node-v<version>` release by the **Node Prebuilds** workflow (`.github/workflows/node-prebuilds.yml`, `workflow_dispatch`); the single `gigastt` package is then published.

Caveat: `npm install --ignore-scripts` skips the postinstall, so the binary is not fetched — `require('gigastt')` then errors with instructions to run `node install.js`. The current main ASR bundle (~310 MiB) is **not** bundled either; side-load it at runtime (e.g. `gigastt download`).

## License

MIT.

## Optional GigaAM v4 file engine (Linux x86-64 GNU)

The separate `V4Engine` exposes explicit local FP32 CPU file profiles.
Build the addon from source with `v4-mkl` enabled, for example
`npm run build -- --features v4-mkl`. Provision the validated pack for the
selected profile and a trusted local MKL runtime. Default prebuilt artifacts
continue to provide the v3 `Engine` and `Stream` APIs. See [embedding and packaging](../../docs/embedding-packaging.md#optional-gigaam-v4-file-engine).

```js
const { V4Engine, v4Supported } = require('gigastt');
if (!v4Supported()) throw new Error('This addon has no v4 backend');
const mkl = '/path/to/mkl-runtime';
const engine = new V4Engine('/path/to/rnnt-pack', mkl, 'e2e');
// For bilingual CTC: V4Engine.loadCtc('/path/to/ctc-pack', mkl, 'raw')
// For Multilingual-v2: V4Engine.loadMultilingualV2('/path/to/ml-pack', mkl, 'e2e', 'ru-en')
const result = await engine.transcribeFile('recording.wav');
console.log(result.text, result.words, result.tokens);
```

Choose `raw` or `e2e` explicitly for each profile. Multilingual-v2 uses one
fixed language hint for the lifetime of the engine. Omit it for `auto`, or
use the [supported tag syntax](../../docs/multilingual-v2.md#conditioning-not-language-detection),
including `kz` as an alias for `kk`.

Supported containers are decoded to mono 16 kHz PCM (20 ms minimum, 30 s
maximum). The result contains `style`, `text`, `words`, `tokens`, `durationS`
and optional aggregate `confidence`. In RNNT profiles, token IDs are
SentencePiece vocabulary indexes and frames are emission frames. In CTC,
token IDs are character vocabulary indexes, including spaces. Each token
carries the first frame of its collapsed run. Token and word confidence values are uncalibrated model
scores. The constructor and factories load synchronously. File transcription
runs off the JS event loop, and each native engine serializes inference. There is no v4 streaming, cancellation API,
diarization, VAD, hotword biasing, long-form chunking or automatic fallback.
Unsupported builds report `UnsupportedCapability`. Invalid style and
language hints report `InvalidArgument`. Load failures report `ModelNotFound`, audio/decode failures
`InvalidAudio`, duration violations `AudioTooLong`, and other failures
`Inference` (with `Cancelled` reserved for a native cancellation error).

To check the native addon interface locally, run
`node __test__/v4-capability.cjs` from this directory. Pass `--v4-mkl` for a
feature-enabled addon. Set `GIGASTT_TEST_ADDON` to load an explicit `.node`
file. This check uses temporary empty pack directories.
