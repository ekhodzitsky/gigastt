# @gigastt/client

Typed TypeScript WebSocket client for the
[gigastt](https://github.com/ekhodzitsky/gigastt) speech-to-text server
(GigaAM v3, Russian ASR). Protocol version **1.0** (`PROTOCOL_VERSION` in
`crates/gigastt-core/src/protocol/mod.rs`). Works in **Node.js ≥ 20** and in
**browsers**.

- Typed `ReadyMessage` / `Transcript` (partial & final) / `ServerError` events
  with all protocol fields, including `words[]`, `error.code` and
  `error.retry_after_ms`
- Callback-based dispatch (`onPartial` / `onFinal` / `onError` / `onClose`)
- Optional automatic reconnect with exponential backoff that honors the
  server's `retry_after_ms` hint exactly on pool-saturation backpressure
- `AbortController` governs the whole client lifetime
- Transport: the global `WebSocket` (browsers, Node ≥ 22), the `ws` package as
  an automatic Node fallback, or any transport injected via `webSocketFactory`

## Install

```sh
git clone https://github.com/ekhodzitsky/gigastt
cd gigastt/sdks/js
npm ci
npm run build
npm pack
# From your application directory:
# npm install /absolute/path/to/gigastt/sdks/js/gigastt-client-0.1.0.tgz
```

The public npm registry does not currently publish `@gigastt/client` (checked
2026-10-22). Install the built source package above; `npm install gigastt` installs
the separate native engine binding, not this WebSocket client.

The `ws` package is a regular dependency but is only loaded (via dynamic
import) when no global `WebSocket` exists; browser bundlers can safely mark it
external — it is never imported on the browser path.

## Quickstart

Feed raw little-endian mono PCM16, not a container. For example, prepare a file:

```sh
ffmpeg -i recording.wav -f s16le -acodec pcm_s16le -ac 1 -ar 16000 recording.pcm
```

A WAV header is not always 44 bytes; removing a fixed prefix is not WAV decoding.


```ts
import { GigasttClient, DEFAULT_URL } from "@gigastt/client";
import { readFile } from "node:fs/promises";

const controller = new AbortController();

const client = await GigasttClient.connect(DEFAULT_URL, {
  sampleRate: 16000, // must be one of the server's supported_rates
  signal: controller.signal,
  reconnect: { minDelayMs: 250, maxDelayMs: 5000, maxAttempts: 10 },
  handlers: {
    onPartial: (t) => process.stdout.write(`\r  ... ${t.text}`),
    onFinal: (t) => {
      console.log(`\n>>> ${t.text}`);
      for (const w of t.words ?? []) {
        console.log(`    ${w.start.toFixed(2)}s-${w.end.toFixed(2)}s ${w.word} (${w.confidence})`);
      }
    },
    onError: (err) => console.error(`server error ${err.code}: ${err.message}`),
    onClose: ({ intentional, error }) => {
      if (!intentional) console.error("connection lost:", error);
    },
  },
});

console.log(`connected: ${client.ready.model} @ ${client.ready.sample_rate} Hz`);

// Stream the prepared raw 16 kHz mono PCM16 file in chunks.
const pcm = await readFile("recording.pcm");
for (let offset = 0; offset < pcm.byteLength; offset += 32768) {
  client.sendPCM(pcm.subarray(offset, offset + 32768));
}

client.stop(); // ask the server to flush and emit the final transcript
```

## Behavior notes

- **Configure first.** `connect` sends `configure` with `protocol_version` and any
  requested rate and diarization, then waits for `ready`. An explicit rate outside
  a nonempty `supported_rates` list rejects with `ServerError` code `invalid_sample_rate`
  before `onReady`. A version mismatch rejects with `unsupported_protocol_version`.
- **Stop requests completion.** `stop()` sends one terminal request; repeating
  it while that request is outstanding does not send another. Sending Stop
  successfully is not proof of finalization. The SDK never reconnects after
  an active Stop attempt. A completed Stop under the policy below fires
  `onClose({ intentional: true })`; a failed send, missing terminal Final,
  post-Stop server Error, or incompatible close fires
  `onClose({ intentional: false, error })`. Calling Stop while reconnecting
  throws, because no new Stop was attempted. Each valid wire Final is delivered
  via `onFinal`; `onClose` fires once. Late events from a replaced connection
  cannot complete the current session.
- **Reconnect.** Transient failures (network drops, abnormal closes) retry with
  exponential backoff from `minDelayMs` up to `maxDelayMs`, bounded by
  `maxAttempts` (0 = unlimited). Server errors are retried **only** when they
  carry `retry_after_ms` (transient backpressure such as pool saturation), and
  then the client waits exactly that hint. Fatal errors
  (`unsupported_protocol_version`, `invalid_sample_rate`, …) are never retried.
  While a reconnect is in flight, `sendPCM` throws — the SDK does not buffer
  audio across reconnects; drop or retry frames explicitly.
- **Abort.** Aborting the signal rejects a pending `connect`, interrupts
  reconnect backoff with an `AbortError`, and closes an established session.
  Explicit `close()` or signal cancellation is intentional, even when a
  pending Stop has not completed; it is not a Stop acknowledgement.

## Stop completion by wire dialect

`onFinal` delivers interrupted text with `truncated: true`. Trailing words
may be missing. Such a Final never acknowledges Stop, even with
`endpoint_reason: "stop"`. To recover, reconnect, replay the buffered
utterance, call `stop()` and replace the incomplete text with the new result.
For `ready.version` 1.3, 1.4 or 1.5, acknowledgement requires a valid Final
on the current connection after Stop with `is_final: true` and
`endpoint_reason: "stop"`. Automatic, malformed and earlier finals do not
acknowledge Stop. Close code 1000 completes a confirmed Stop. Only protocols
1.0–1.3 also accept code 1006 after a qualifying Final. Native 1.4 and 1.5
reject abnormal closure. These rules do not expand the SDK's supported
model-selection profiles.

For advertised versions 1.0–1.2 only, an otherwise valid Final without an
endpoint reason received after Stop followed by 1000 or 1006 is accepted as
legacy-compatible completion. These older messages cannot distinguish an
in-flight automatic Final from a Stop acknowledgement; this fallback is not
proof of an explicit server acknowledgement. A known automatic endpoint reason
is never accepted, and absent-reason fallback is not applied to unknown or
newer dialects.

## Compatibility policy

The SDK pins protocol `1.0` (`PROTOCOL_VERSION`). Additive protocol changes are
tolerated by design: unknown JSON fields and unknown message types are ignored
on decode. A server that cannot speak protocol 1.x rejects the session during
the handshake.

## Testing

Unit tests run against an in-process mock WebSocket server (`ws` package +
vitest):

```sh
npm install
npm test          # vitest run
npm run typecheck # tsc --noEmit (strict)
npm run build     # emit dist/ (ESM + .d.ts)
```

### Integration test against a live server

For a real protocol 1.5 session, see the [Multilingual-v2 SDK check](../../docs/multilingual-v2.md#live-go-and-typescript-sdk-check).

Requires a running server with the model (~310 MiB for the current main ASR bundle):

```sh
# once: download the model (~310 MiB for the current main ASR bundle), then start the server from the repository root
cargo run -- download
cargo run --release -- serve

# in another terminal, from this directory
GIGASTT_TEST_WS_URL=ws://127.0.0.1:9876/v1/ws npx vitest run test/live.test.ts
```

The live test (`test/live.test.ts`) is skipped unless `GIGASTT_TEST_WS_URL` is
set; it streams a generated sine tone and asserts a complete
ready → audio → stop → final session.

## Publishing

For a maintainer publishing the source package:
`npm publish --access public` from this directory (runs `prepublishOnly` →
`npm run build`). Versioning follows the monorepo release process; publishing
is done by a human during the release, **not** from CI.

## License

MIT — see [LICENSE](../../LICENSE).

The optional `endpointSilenceMs: 1000` setting requires server protocol 1.3. It controls
decoder blank-run endpoint duration (40–2000 ms, default 600), only in auto mode
without VAD. It is not acoustic silence detection. When set, the SDK requests
protocol 1.3 so older servers reject the handshake instead of ignoring the
setting. When omitted, the SDK retains its protocol 1.0 compatibility.

## Native GigaAM v4 opt-in

Connect to a server that explicitly provisions the native v4 streaming pack:

```ts
const client = await GigasttClient.connect(DEFAULT_URL, {
  nativeV4: { transcriptStyle: "raw", futureContextMs: 320 },
  handlers: { onPartial: (event) => console.log(event.native_delta?.text) },
});
```

Use 16 kHz mono signed little-endian PCM16 and the `ready.native_v4` packet
limit. The SDK requires the new subprotocol and matches the Ready profile;
without `nativeV4`, the legacy SDK behavior is unchanged. `text`/`words` are
cumulative snapshots; optionally consume `native_delta` once per message.
Calling Stop finalizes and closes. Reconnect starts a fresh state without
replaying audio. A custom WebSocket factory must forward the optional
subprotocol list and expose the resulting negotiated `protocol`.

### Multilingual-v2 native conditioning (protocol 1.5)

Choose the Multilingual-v2 RNNT family explicitly. This option describes the
source SDK; build and install it from the checkout as shown above, rather than
assuming a new npm package release. The server must provision its matching
FP32 native pack; an unconditioned v4 or legacy server is not a fallback.

```ts
const client = await GigasttClient.connect(DEFAULT_URL, {
  nativeV4: {
    modelFamily: "gigaam_multilingual_v2",
    transcriptStyle: "e2e",
    futureContextMs: 320,
    languageHint: "kk-kz-en",
  },
});
const capability = client.ready.native_v4;
if (capability?.model_family === "gigaam_multilingual_v2") {
  console.log(capability.language_conditioning.vector);
}
```

Use raw or e2e, context 160/320/640 ms and 16 kHz mono PCM16 (manual Stop,
no more than the negotiated packet cap, at most 32,000 bytes). Omitting
`languageHint` uses the server's startup default; explicit `"auto"` instead
requests the auto conditioning slot. Supported tags in vector order are
`auto, ru, en, kk, ky, uz, be, fr, es, ba, ka, hy, ro, tk, az, tg, de, it, nl, pl, pt, tt`.
Tags are case-insensitive and hyphen-separated. After trimming the whole
expression, the server requires ASCII and at most 128 bytes; duplicate
lowercase spellings collapse before per-tag trimming and the `kz` alias
maps to `kk`. Thus `ru-ru-en` weights Russian and English equally, whereas
`kk-kz-en` weights Kazakh twice as much as English. Distinct spellings with
different internal whitespace can also contribute to one slot.

The SDK sends the explicit hint in both the URL and Configure frame,
rejects conflicting or duplicate selectors before dialing (a single
URL hint with the same effective vector is accepted), and validates the
Ready capability, 32 finite normalized weights, reserved zero slots and tag metadata.
The returned vector is an input to recognition, **not detected language**.
Reconnect retains the selected hint; create a fresh connection to change
it. Omitting the family in the existing `nativeV4` options keeps protocol 1.4;
without `nativeV4`, the legacy SDK contract is unchanged.
