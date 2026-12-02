# gigastt-go

Typed Go WebSocket client for the [gigastt](https://github.com/ekhodzitsky/gigastt)
speech-to-text server (GigaAM v3, Russian ASR). Protocol version **1.0**
(`PROTOCOL_VERSION` in `crates/gigastt-core/src/protocol/mod.rs`).

- Typed `Ready` / `Transcript` (partial & final) / `ServerError` events with all
  protocol fields, including `words[]`, `error.code` and `error.retry_after_ms`
- Callback-based dispatch (`OnPartial` / `OnFinal` / `OnError` / `OnClose`)
- Optional automatic reconnect with exponential backoff that honors the
  server's `retry_after_ms` hint exactly on pool-saturation backpressure
- Single serialized writer; safe for concurrent `SendPCM` / `Stop` / `Close`
- `context.Context` governs the whole client lifetime

## Install

```sh
go get github.com/ekhodzitsky/gigastt/sdks/go@latest
```

Requires Go 1.23+.

## Quickstart

Prepare raw little-endian mono PCM16 before streaming:

```sh
ffmpeg -i recording.wav -f s16le -acodec pcm_s16le -ac 1 -ar 16000 recording.pcm
```

WAV headers have variable length; do not strip a fixed 44-byte prefix.
The example prints every final segment and waits for session closure.

```go
package main

import (
	"context"
	"fmt"
	"log"
	"os"
	"time"

	gigastt "github.com/ekhodzitsky/gigastt/sdks/go"
)

func main() {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	closed := make(chan error, 1)

	client, err := gigastt.Dial(ctx, gigastt.DefaultURL,
		gigastt.WithSampleRate(16000), // must be one of the server's supported_rates
		gigastt.WithHandlers(gigastt.Handlers{
			OnPartial: func(t gigastt.Transcript) { fmt.Printf("\r  ... %s", t.Text) },
			OnFinal: func(t gigastt.Transcript) {
				fmt.Printf("\n>>> %s (%.0f%% avg confidence)\n", t.Text, avgConfidence(t)*100)
			},
			OnClose: func(err error) { closed <- err },
			OnError:   func(e *gigastt.ServerError) { log.Printf("server error: %v", e) },
		}),
	)
	if err != nil {
		log.Fatal(err)
	}
	defer client.Close()

	pcm, err := os.ReadFile("recording.pcm")
	if err != nil {
		log.Fatal(err)
	}
	for offset := 0; offset < len(pcm); offset += 32768 {
		end := min(offset+32768, len(pcm))
		if err := client.SendPCM(pcm[offset:end]); err != nil {
			log.Fatal(err)
		}
	}

	if err := client.Stop(); err != nil { // ask the server to finalize
		log.Fatal(err)
	}
	select {
	case err := <-closed:
		if err != nil {
			log.Fatal(err)
		}
	case <-ctx.Done():
		log.Fatal(ctx.Err())
	}
}

func avgConfidence(t gigastt.Transcript) float64 {
	var sum float64
	for _, w := range t.Words {
		sum += w.Confidence
	}
	if len(t.Words) == 0 {
		return 0
	}
	return sum / float64(len(t.Words))
}
```

## Behavior notes

- **Configure first.** `Dial` always sends a `configure` frame pinning
  `protocol_version` (plus `sample_rate` / `diarization` when set) and waits
  for the server's `ready` before returning. A version mismatch fails loudly
  with an `unsupported_protocol_version` `*ServerError` (use `errors.As`).
- **Stop requests completion.** `Stop()` sends one terminal request; repeating
  it while that request is outstanding does not send another. A successful
  write is not proof of finalization. The SDK never reconnects after an active
  Stop attempt. `OnClose(nil)` means a completed Stop under the policy below,
  or explicit `Close()` / cancellation of the caller's context. If the Stop
  write fails, the terminal Final is missing, a server Error arrives after
  Stop, or the close is incompatible, `OnClose` receives an error. Calling Stop
  while reconnecting returns `ErrReconnecting`; no new Stop was attempted.
- **Reconnect.** Transient failures (network drops, abnormal closes) retry with
  exponential backoff from `minBackoff` up to `maxBackoff`, bounded by
  `maxAttempts` (0 = unlimited). Server errors are retried **only** when they
  carry `retry_after_ms` (transient backpressure such as pool saturation), and
  then the client waits exactly that hint. Fatal errors
  (`unsupported_protocol_version`, `invalid_sample_rate`, …) are never retried.
  While a reconnect is in flight, `SendPCM` fails fast with `ErrReconnecting` —
  the SDK does not buffer audio across reconnects.
- **Callbacks** run on the read/connection lifecycle or terminal caller path:
  keep them fast and do not call `Stop`/`Close` synchronously from inside one.
  Each valid wire Final is delivered via `OnFinal`; `OnClose` fires once.
  A late event from a replaced connection cannot complete the current session.

## Stop completion by wire dialect

The server's actual `Ready.Version` determines this policy, not the version
sent in Configure. With protocol 1.3, 1.4 or 1.5, a terminal acknowledgement
requires a valid Final received on the current connection after Stop with
`IsFinal == true` and a non-nil `EndpointReason` pointing to `"stop"`
(the optional field is nil when omitted). Automatic finals, malformed finals,
and earlier finals do not acknowledge Stop. Close code 1000 completes a
confirmed Stop; for older legacy servers advertising 1.0–1.3, code 1006
after the qualifying Final is also accepted for compatibility. Native
protocol 1.4/1.5 does not accept abnormal closure as success.

For advertised versions 1.0–1.2 only, an otherwise valid Final without an
endpoint reason received after Stop followed by 1000 or 1006 is accepted as
legacy-compatible completion. These older messages cannot distinguish an
in-flight automatic Final from a Stop acknowledgement; this fallback is not
proof of an explicit server acknowledgement. A known automatic endpoint reason
is never accepted, and absent-reason fallback is not applied to unknown or
newer dialects.

## Compatibility policy

The SDK pins protocol `1.0` (`gigastt.ProtocolVersion`). Additive protocol
changes are tolerated by design: unknown JSON fields and unknown message types
are ignored on decode. A server that cannot speak protocol 1.x rejects the
session during the handshake.

## Testing

Unit tests run against an in-process mock WebSocket server
(`httptest` + `gorilla/websocket`):

```sh
go test ./...
```

### Integration test against a live server

For a real protocol 1.5 session, see the [Multilingual-v2 SDK check](../../docs/multilingual-v2.md#live-go-and-typescript-sdk-check).

Requires a running server with the model (~310 MiB for the current main ASR bundle):

```sh
# once: download the model (~310 MiB for the current main ASR bundle), then start the server from the repository root
cargo run -- download
cargo run --release -- serve

# in another terminal, from this directory
GIGASTT_TEST_WS_URL=ws://127.0.0.1:9876/v1/ws go test -run Live -v
```

The live test (`live_test.go`) is skipped unless `GIGASTT_TEST_WS_URL` is set;
it streams a generated sine tone and asserts a complete
ready → audio → final session.

## Publishing

The module path is `github.com/ekhodzitsky/gigastt/sdks/go`. Releases are cut
from the monorepo with subdirectory tags of the form `sdks/go/vX.Y.Z` (Go
modules convention). Publishing is part of the human release process and is
**not** performed from CI.

## License

MIT — see [LICENSE](../../LICENSE).

The optional `WithEndpointSilenceMS(1000)` setting requires server protocol 1.3. It controls
decoder blank-run endpoint duration (40–2000 ms, default 600), only in auto mode
without VAD. It is not acoustic silence detection. When set, the SDK requests
protocol 1.3 so older servers reject the handshake instead of ignoring the
setting. When omitted, the SDK retains its protocol 1.0 compatibility.

## Native GigaAM v4 opt-in

Connect to an explicitly provisioned native v4 streaming listener with
`gigastt.WithNativeV4("raw", 320)` passed to `gigastt.Dial`. Choose `raw` or
`e2e` and 160, 320, or 640 ms. The SDK requires the native subprotocol and
matching Ready capability, never falling back to legacy v3. Send 16 kHz mono
signed little-endian PCM16 within `Ready().NativeV4.MaxPacketBytes`.

`Transcript.Text` and `.Words` are cumulative snapshots;
`.NativeDelta` carries only new words, text and tokens. Stop finalizes and
closes, and reconnect does not resume or replay input. Omitting the option
leaves legacy connections unchanged.

## Native conditioned Multilingual-v2 opt-in

With a server explicitly provisioned for the
[Multilingual-v2 native profile](../../docs/multilingual-v2.md#native-conditioned-streaming),
select protocol 1.5 with the Go source SDK's separate option:

```go
hint, err := gigastt.ParseLanguageHint("kk-kz-en")
if err != nil {
    return err
}
client, err := gigastt.Dial(ctx, gigastt.DefaultURL,
    gigastt.WithMultilingualV2("raw", 320, hint),
)
if err != nil {
    return err
}
defer client.Close()
```

Choose raw or e2e and 160, 320 or 640 ms. Use
`gigastt.LanguageHintAuto` to request the auto slot explicitly, or
`gigastt.LanguageHintServerDefault` to omit the hint and use the server's
selected conditioning. `ParseLanguageHint` validates explicit expressions:
case-insensitive hyphen-separated supported tags, with `kz` an alias for
`kk`. Identical lowercased spellings are deduplicated before per-tag trimming
and alias expansion, so `kk-kz-en` has twice the Kazakh weight of English.
See the [server language tags](../../docs/multilingual-v2.md) for the supported
set. Input is conditioning, not language detection.

The SDK validates the negotiated protocol, explicit RNNT FP32 profile,
16 kHz rate, manual endpoint mode, style/context, packet limit and
`Ready().NativeV4.LanguageConditioning` metadata before accepting PCM.
Explicit hints must match the exact float32 conditioning vector; omitted
hints accept a valid normalized server vector, not necessarily auto.
Conflicting, malformed or duplicate selectors fail without a legacy
fallback. Configure only confirms the selection. To change it, close the
client and Dial a new connection; automatic reconnect keeps the same
options and does not replay PCM.

As with the bilingual native profile, send nonempty whole 16 kHz mono
little-endian PCM16 packets within the advertised cap. Stop ends the
session under the [Stop completion policy](#stop-completion-by-wire-dialect).
This option does not change legacy or protocol 1.4 selection,
claim accuracy for particular tags, add models, or change the server.
