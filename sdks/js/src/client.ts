import {
  PROTOCOL_VERSION,
  NATIVE_V4_PROTOCOL_VERSION,
  MULTILINGUAL_V2_NATIVE_PROTOCOL_VERSION,
  NATIVE_V4_SUBPROTOCOL,
  ServerError,
  parseServerMessage,
} from "./types.js";
import type { ReadyMessage, Transcript } from "./types.js";
import { languageHintVector, matchesLanguageConditioning } from "./language-hint.js";

/** Automatic-reconnect policy. Presence of this option enables reconnects. */
export interface ReconnectOptions {
  /** Initial backoff in milliseconds (default 250). */
  minDelayMs?: number;
  /** Maximum backoff in milliseconds (default 5000). */
  maxDelayMs?: number;
  /** Retry budget per outage; 0 retries forever (default 0). */
  maxAttempts?: number;
}

/** Terminal close notification delivered exactly once. */
export interface CloseInfo {
  /**
   * True when the session ended intentionally: `close()` was called, the
   * session completed via `stop()` under the negotiated dialect's completion
   * policy, or the AbortSignal fired. A requested but unsuccessful Stop is false.
   */
  intentional: boolean;
  /** Underlying error for unintentional closes. */
  error?: unknown;
}

/** Event callbacks. Callbacks must not call `stop()`/`close()` re-entrantly. */
export interface ClientHandlers {
  /** Called after each successful handshake, including reconnects. */
  onReady?: (msg: ReadyMessage) => void;
  /** Called for every partial (interim) transcript. */
  onPartial?: (t: Transcript) => void;
  /** Called for every final transcript, including interrupted utterances. */
  onFinal?: (t: Transcript) => void;
  /** Called for every server error message. */
  onError?: (err: ServerError) => void;
  /** Called exactly once when the client is permanently done. */
  onClose?: (info: CloseInfo) => void;
}

/** Minimal structural subset of the WebSocket API used by this SDK. */
export interface WebSocketLike {
  binaryType: string;
  readonly readyState: number;
  readonly protocol?: string;
  send(data: string | ArrayBufferLike | ArrayBufferView): void;
  close(code?: number, reason?: string): void;
  onopen: ((ev: unknown) => void) | null;
  onmessage: ((ev: { data: unknown }) => void) | null;
  onerror: ((ev: unknown) => void) | null;
  onclose:
    | ((ev: { code?: number; reason?: string; wasClean?: boolean }) => void)
    | null;
}

/** Factory for WebSocket instances (inject a custom transport). */
export type WebSocketFactory = (url: string, protocols?: string[]) => WebSocketLike;

/** Explicit native cached v4 session selection. */
export interface NativeV4Options {
  /** Omitting the family retains the existing unconditioned v4 dialect. */
  modelFamily?: "gigaam_v4";
  languageHint?: never;
  /** Recognition head; defaults to RNNT for existing clients. */
  head?: "rnnt" | "ctc";
  futureContextMs: 160 | 320 | 640;
  transcriptStyle: "raw" | "e2e";
}

/** Explicit Multilingual-v2 RNNT native protocol 1.5 selection. */
export interface MultilingualV2NativeOptions extends Omit<
  NativeV4Options, "modelFamily" | "head" | "languageHint"
> {
  modelFamily: "gigaam_multilingual_v2";
  head?: "rnnt";
  /** Omit to use the server default, or supply auto or hyphen-separated tags. */
  languageHint?: string;
}

export interface ClientOptions {
  /** Require the selected native cached profile and exact Ready; never fall back. */
  nativeV4?: NativeV4Options | MultilingualV2NativeOptions;
  /**
   * Input audio sample rate in Hz; must be one of the server's
   * `supported_rates`. Default: server default (48000).
   */
  sampleRate?: number;
  /** Enable speaker diarization for the session (if the server supports it). */
  diarization?: boolean;
  /** Decoder blank-run duration (40–2000 ms); requires server protocol 1.3. */
  endpointSilenceMs?: number;
  /**
   * AbortSignal governing the whole client lifetime: aborting rejects a
   * pending `connect`, interrupts reconnect backoff, and closes the socket.
   */
  signal?: AbortSignal;
  /** Reconnect policy. Absent: a dropped connection ends the client. */
  reconnect?: ReconnectOptions;
  /** Event callbacks. */
  handlers?: ClientHandlers;
  /**
   * Custom WebSocket transport. Default: the global `WebSocket` (browsers,
   * Node 22+), falling back to the `ws` package when no global exists.
   */
  webSocketFactory?: WebSocketFactory;
  /** Handshake + ready-wait timeout in milliseconds (default 10000). */
  dialTimeoutMs?: number;
}

/** PCM audio accepted by {@link GigasttClient.sendPCM}. */
export type PcmData = ArrayBufferLike | ArrayBufferView;

const WS_OPEN = 1;

type CloseEvent = { code?: number; reason?: string };
interface StopAttempt {
  socket: WebSocketLike;
  version: string;
  acknowledged: boolean;
  serverError?: ServerError;
  writing: boolean;
  pendingClose?: CloseEvent;
}

function legacyStopDialect(version: string): boolean {
  return version === "1.0" || version === "1.1" || version === "1.2";
}

function validFinal(final: Transcript): boolean {
  return final.is_final === true && typeof final.text === "string" &&
    typeof final.timestamp === "number" && Number.isFinite(final.timestamp) &&
    (!Object.hasOwn(final, "truncated") || typeof final.truncated === "boolean") &&
    (!Object.hasOwn(final, "endpoint_reason") || typeof final.endpoint_reason === "string") &&
    (final.words === undefined || final.words === null || Array.isArray(final.words));
}

function stopFinalAcknowledges(version: string, final: Transcript): boolean {
  if (final.truncated) return false;
  if (final.endpoint_reason !== undefined) return final.endpoint_reason === "stop";
  // Older dialects cannot distinguish an in-flight automatic Final from a
  // Stop Final. This fallback is legacy compatibility, not a verified ack.
  return legacyStopDialect(version);
}

function completedStopClose(version: string, code?: number): boolean {
  return code === 1000 || (code === 1006 && (legacyStopDialect(version) || version === "1.3"));
}

/**
 * Typed WebSocket client for one gigastt transcription session.
 *
 * Create with {@link GigasttClient.connect}, stream PCM16 audio with
 * {@link sendPCM}, finalize with {@link stop}, release with {@link close}.
 */
export class GigasttClient {
  private ws: WebSocketLike | null = null;
  private readyMessage: ReadyMessage | null = null;
  private closed = false;
  private stopAttempt: StopAttempt | null = null;
  private closeFired = false;
  private abortHandler: (() => void) | null = null;
  private factoryPromise: Promise<WebSocketFactory> | null = null;

  private constructor(
    private readonly url: string,
    private readonly opts: ClientOptions,
  ) {}

  /**
   * Connects to `url` (pass {@link DEFAULT_URL} for a default local server),
   * sends the `configure` frame (protocol version pinning plus negotiated
   * options), and waits for the server's `ready` message.
   *
   * Throws a {@link ServerError} when the server rejects the session. With
   * `reconnect` set, transient failures are retried first (see
   * {@link ReconnectOptions}); the server's `retry_after_ms` hint is honored
   * exactly.
   */
  static async connect(
    url: string,
    options: ClientOptions = {},
  ): Promise<GigasttClient> {
    if (options.signal?.aborted === true) throw abortError();
    // Validate the same rate we send, even if the caller later edits options.
    const selected = options.nativeV4 === undefined ? { ...options }
      : { ...options, nativeV4: { ...options.nativeV4 } };
    const rate = selected.sampleRate;
    if (selected.nativeV4 === undefined && rate !== undefined &&
        (!Number.isInteger(rate) || rate <= 0 || rate > 0xffffffff)) {
      throw new ServerError({ code: "invalid_sample_rate", message: "sampleRate must be a positive uint32" });
    }
    const silence = selected.endpointSilenceMs;
    if (selected.nativeV4 === undefined && silence !== undefined &&
        (!Number.isInteger(silence) || silence < 40 || silence > 2000)) {
      throw new ServerError({
        code: "invalid_endpoint_silence_ms",
        message: "endpointSilenceMs must be an integer between 40 and 2000 ms",
      });
    }
    const client = new GigasttClient(nativeV4URL(url, selected), selected);
    client.registerAbortHandler();
    try {
      const ready = await client.dialWithRetry();
      client.throwIfAborted();
      client.readyMessage = ready;
      options.handlers?.onReady?.(ready);
      return client;
    } catch (err) {
      // The session never started; onClose is not fired for connect failures.
      client.unregisterAbortHandler();
      client.closed = true;
      throw err;
    }
  }

  /** The ready message from the current connection. */
  get ready(): ReadyMessage {
    if (this.readyMessage === null) {
      throw new Error("gigastt: not connected");
    }
    return this.readyMessage;
  }

  /** Whether the socket is currently connected. */
  get connected(): boolean {
    return this.ws !== null && this.ws.readyState === WS_OPEN;
  }

  /**
   * Sends one binary frame of raw PCM16 signed little-endian mono audio at
   * the negotiated sample rate. Frames may be up to the server's
   * `--ws-frame-max-bytes` (default 512 KiB).
   *
   * Throws while a reconnect is in flight and after `close()` — the SDK does
   * not buffer audio across reconnects; callers must retry or drop frames.
   */
  sendPCM(data: PcmData): void {
    if (this.closed) throw new Error("gigastt: client is closed");
    const ws = this.ws;
    if (ws === null || ws.readyState !== WS_OPEN) {
      throw new Error("gigastt: reconnecting, not connected");
    }
    const cap = this.readyMessage?.native_v4?.max_packet_bytes;
    if (this.opts.nativeV4 !== undefined && cap !== undefined &&
        (data.byteLength === 0 || data.byteLength % 2 !== 0 || data.byteLength > cap)) {
      throw new Error("gigastt: invalid native v4 PCM16 packet size");
    }
    ws.send(data);
  }

  /**
   * Requests terminal finalization. A successful send is not completion:
   * onClose reports whether the terminal Final and close qualified.
   * Reconnect is suppressed after the active Stop attempt.
   */
  stop(): void {
    if (this.closed) throw new Error("gigastt: client is closed");
    const ws = this.ws;
    if (this.stopAttempt !== null && this.stopAttempt.socket === ws) return;
    if (ws === null || ws.readyState !== WS_OPEN) {
      throw new Error("gigastt: reconnecting, not connected");
    }
    const attempt: StopAttempt = {
      socket: ws, version: this.readyMessage?.version ?? "", acknowledged: false, writing: true,
    };
    this.stopAttempt = attempt;
    try {
      ws.send(JSON.stringify({ type: "stop" }));
    } catch (error) {
      attempt.writing = false;
      this.endStop(ws, { intentional: false, error }, true);
      throw error;
    }
    attempt.writing = false;
    // A custom transport may deliver a terminal event synchronously in send().
    if (attempt.pendingClose !== undefined) this.handleSessionClose(ws, attempt.pendingClose);
  }

  /**
   * Terminates the client: closes the socket and cancels any in-flight
   * reconnect backoff. Idempotent.
   */
  close(): void {
    if (this.closed) return;
    this.closed = true;
    this.unregisterAbortHandler();
    const ws = this.ws;
    this.ws = null;
    if (ws !== null) {
      try {
        ws.close(1000, "client closing");
      } catch {
        // Tearing down anyway.
      }
    }
    this.fireClose({ intentional: true });
  }

  // ---------------------------------------------------------------------

  private registerAbortHandler(): void {
    if (this.opts.signal === undefined) return;
    this.abortHandler = () => this.close();
    if (this.opts.signal.aborted) {
      // Defer so callers observe a consistent async failure path.
      queueMicrotask(() => this.abortHandler?.());
      return;
    }
    this.opts.signal.addEventListener("abort", this.abortHandler, {
      once: true,
    });
  }

  private unregisterAbortHandler(): void {
    if (this.opts.signal !== undefined && this.abortHandler !== null) {
      this.opts.signal.removeEventListener("abort", this.abortHandler);
      this.abortHandler = null;
    }
  }

  /** Fires onClose exactly once. */
  private fireClose(info: CloseInfo): void {
    if (this.closeFired) return;
    this.closeFired = true;
    this.opts.handlers?.onClose?.(info);
  }

  private async resolveFactory(): Promise<WebSocketFactory> {
    if (this.opts.webSocketFactory !== undefined) {
      return this.opts.webSocketFactory;
    }
    if (this.factoryPromise === null) {
      this.factoryPromise = (async () => {
        if (typeof WebSocket !== "undefined") {
          return (url: string, protocols?: string[]) =>
            (protocols === undefined ? new WebSocket(url) : new WebSocket(url, protocols)) as unknown as WebSocketLike;
        }
        // Node without a global WebSocket: use the `ws` package.
        const mod = await import("ws");
        const WS = mod.WebSocket;
        return (url: string, protocols?: string[]) => (protocols === undefined ? new WS(url) : new WS(url, protocols)) as unknown as WebSocketLike;
      })();
    }
    return this.factoryPromise;
  }

  /**
   * Dials until success, a non-transient error, the attempt budget is
   * exhausted, or the AbortSignal fires.
   */
  private async dialWithRetry(): Promise<ReadyMessage> {
    const rec = this.opts.reconnect;
    const minDelay = rec?.minDelayMs ?? 250;
    const maxDelay = rec?.maxDelayMs ?? 5000;
    const maxAttempts = rec?.maxAttempts ?? 0;
    let backoff = minDelay;
    let attempt = 0;
    for (;;) {
      try {
        return await this.dialOnce();
      } catch (err) {
        if (rec === undefined || !isTransient(err)) throw err;
        attempt++;
        if (maxAttempts > 0 && attempt > maxAttempts) {
          throw err instanceof Error
            ? err
            : new Error(`gigastt: giving up after ${attempt} attempts`);
        }
        let wait = backoff;
        if (err instanceof ServerError && err.retryAfterMs !== undefined) {
          // Honor the server's explicit retry hint exactly.
          wait = err.retryAfterMs;
        }
        await sleep(wait, this.opts.signal);
        backoff = Math.min(backoff * 2, maxDelay);
      }
    }
  }

  /**
   * Opens one WebSocket, sends the configure frame, and waits for `ready`.
   * A server error received before ready rejects with a {@link ServerError}.
   */
  private async dialOnce(): Promise<ReadyMessage> {
    this.throwIfAborted();
    const factory = await waitForFactory(this.resolveFactory(), this.opts.signal);
    this.throwIfAborted();
    const native = this.opts.nativeV4;
    const ws = native === undefined ? factory(this.url) : factory(this.url, [NATIVE_V4_SUBPROTOCOL]);
    ws.binaryType = "arraybuffer";
    const dialTimeoutMs = this.opts.dialTimeoutMs ?? 10_000;

    return await new Promise<ReadyMessage>((resolve, reject) => {
      let settled = false;
      const timer = setTimeout(() => {
        fail(new Error("gigastt: timed out waiting for ready"));
      }, dialTimeoutMs);

      const onAbort = (): void => fail(abortError());

      const cleanup = (): void => {
        clearTimeout(timer);
        this.opts.signal?.removeEventListener("abort", onAbort);
        ws.onopen = null;
        ws.onmessage = null;
        ws.onerror = null;
        ws.onclose = null;
      };
      const fail = (err: unknown): void => {
        if (settled) return;
        settled = true;
        cleanup();
        try {
          // Node ws emits an error before close when cancelling a pending upgrade.
          if (ws.readyState === 0) {
            ws.onerror = () => {};
            ws.onclose = () => { ws.onerror = ws.onclose = null; };
          }
          ws.close();
        } catch {
          // Ignore.
        }
        reject(err);
      };

      this.opts.signal?.addEventListener("abort", onAbort, { once: true });
      // A custom factory may have aborted synchronously before we subscribed.
      if (this.closed || this.opts.signal?.aborted) return onAbort();

      ws.onopen = () => {
        if (settled) return;
        if (native !== undefined && ws.protocol !== NATIVE_V4_SUBPROTOCOL) {
          fail(nativeV4Mismatch());
          return;
        }
        ws.send(
          JSON.stringify({
            type: "configure",
            protocol_version: native !== undefined
              ? native.modelFamily === "gigaam_multilingual_v2"
                ? MULTILINGUAL_V2_NATIVE_PROTOCOL_VERSION : NATIVE_V4_PROTOCOL_VERSION
              : this.opts.endpointSilenceMs !== undefined ? "1.3" : PROTOCOL_VERSION,
            ...(native !== undefined ? { sample_rate: 16000, future_context_ms: native.futureContextMs,
              transcript_style: native.transcriptStyle } : this.opts.sampleRate !== undefined
              ? { sample_rate: this.opts.sampleRate } : {}),
            ...(native?.modelFamily === "gigaam_multilingual_v2" && native.languageHint !== undefined
              ? { language_hint: native.languageHint } : {}),
            ...(this.opts.endpointSilenceMs !== undefined
              ? { endpoint_silence_ms: this.opts.endpointSilenceMs }
              : {}),
            ...(this.opts.diarization !== undefined
              ? { diarization: this.opts.diarization }
              : {}),
          }),
        );
      };
      ws.onmessage = (ev) => {
        const msg = parseServerMessage(normalizeData(ev.data));
        if (msg === null) return; // Not a server message: keep waiting.
        if (settled) return;
        if (msg.type === "ready") {
          if (native !== undefined && !matchesNativeV4(msg, native)) {
            fail(nativeV4Mismatch());
            return;
          }
          const rate = this.opts.sampleRate;
          const rates = msg.supported_rates;
          if (native === undefined && rate !== undefined && Array.isArray(rates) &&
              rates.length > 0 && !rates.includes(rate)) {
            fail(new ServerError({ code: "invalid_sample_rate", message: `Server does not support ${rate} Hz` }));
            return;
          }
          settled = true;
          const { type: _type, ...ready } = msg;
          cleanup();
          if (this.closed) {
            // Aborted while the handshake was completing: do not leak the socket.
            try {
              ws.close();
            } catch {
              // Ignore.
            }
            reject(abortError());
            return;
          }
          this.ws = ws;
          this.readyMessage = ready;
          this.attachSessionHandlers(ws);
          resolve(ready);
        } else if (msg.type === "error") {
          if (native?.modelFamily === "gigaam_multilingual_v2" && (
            typeof msg.code !== "string" || typeof msg.message !== "string" ||
            (msg.retry_after_ms !== undefined && (!Number.isInteger(msg.retry_after_ms) ||
              msg.retry_after_ms < 0 || msg.retry_after_ms > 0xffffffff))
          )) {
            fail(nativeV4Mismatch());
          } else {
            fail(new ServerError(msg));
          }
        }
        // Other pre-ready message types: ignore (forward compatibility).
      };
      ws.onerror = () => {
        // A close event follows; failure is reported there.
      };
      ws.onclose = (ev) => {
        fail(
          new Error(
            `gigastt: connection closed before ready (code ${ev.code ?? "unknown"})`,
          ),
        );
      };
    });
  }

  /** Attaches the steady-state handlers to an established connection. */
  private attachSessionHandlers(ws: WebSocketLike): void {
    ws.onmessage = (ev) => {
      // Late events from a replaced/closed socket cannot mutate the active
      // session, acknowledge Stop, or deliver duplicate terminal callbacks.
      if (this.closed || this.ws !== ws) return;
      const msg = parseServerMessage(normalizeData(ev.data));
      if (msg === null) return;
      const handlers = this.opts.handlers;
      const attempt = this.stopAttempt?.socket === ws ? this.stopAttempt : null;
      switch (msg.type) {
        case "ready":
          // A second ready within one connection is unexpected; ignore it.
          break;
        case "partial":
        case "final": {
          const { type, ...segment } = msg;
          if (type === "partial") {
            handlers?.onPartial?.(segment);
          } else if (validFinal(segment)) {
            if (attempt !== null && stopFinalAcknowledges(attempt.version, segment)) {
              attempt.acknowledged = true;
            }
            handlers?.onFinal?.(segment);
          }
          break;
        }
        case "error": {
          const error = new ServerError(msg);
          if (attempt !== null && attempt.serverError === undefined) {
            attempt.serverError = error;
          }
          handlers?.onError?.(error);
          break;
        }
      }
    };
    ws.onerror = () => {
      // A close event follows; handled there.
    };
    ws.onclose = (ev) => this.handleSessionClose(ws, ev);
  }

  private endStop(ws: WebSocketLike, info: CloseInfo, closeSocket = false): void {
    if (this.closed || this.ws !== ws) return;
    this.ws = null;
    this.closed = true;
    this.unregisterAbortHandler();
    if (closeSocket) {
      try { ws.close(); } catch { /* Already failing; terminate locally. */ }
    }
    this.fireClose(info);
  }

  /** Decides whether a session-level close ends the client or reconnects. */
  private handleSessionClose(ws: WebSocketLike, ev: CloseEvent): void {
    if (this.closed || this.ws !== ws) return;
    const attempt = this.stopAttempt;
    if (attempt !== null && attempt.socket === ws) {
      // Defer any synchronous close until send() has succeeded.
      if (attempt.writing) {
        attempt.pendingClose ??= ev;
        return;
      }
      const closeError = new Error(
        `gigastt: connection closed by server (code ${ev.code ?? "unknown"})`,
      );
      if (attempt.serverError !== undefined) {
        this.endStop(ws, { intentional: false, error: attempt.serverError });
      } else if (!attempt.acknowledged) {
        this.endStop(ws, { intentional: false, error: new Error(
          "gigastt: Stop ended without a terminal Final", { cause: closeError },
        ) });
      } else if (!completedStopClose(attempt.version, ev.code)) {
        this.endStop(ws, { intentional: false, error: closeError });
      } else {
        this.endStop(ws, { intentional: true });
      }
      return;
    }
    this.ws = null;
    if (this.opts.reconnect === undefined) {
      this.closed = true;
      this.unregisterAbortHandler();
      this.fireClose({
        intentional: false,
        error: new Error(
          `gigastt: connection closed by server (code ${ev.code ?? "unknown"})`,
        ),
      });
      return;
    }
    // Reconnect in the background; handlers observe onReady on success or
    // onClose on failure.
    void this.dialWithRetry()
      .then((ready) => {
        if (this.closed) return;
        this.readyMessage = ready;
        this.opts.handlers?.onReady?.(ready);
      })
      .catch((err: unknown) => {
        if (this.closed) return;
        this.closed = true;
        this.unregisterAbortHandler();
        this.fireClose({ intentional: isAbortError(err), error: err });
      });
  }

  private throwIfAborted(): void {
    if (this.opts.signal?.aborted === true) throw abortError();
  }
}

/** Converts any incoming frame payload to a string for JSON parsing. */
function normalizeData(data: unknown): unknown {
  if (typeof data === "string") return data;
  if (data instanceof ArrayBuffer) {
    return new TextDecoder().decode(data);
  }
  if (ArrayBuffer.isView(data)) {
    return new TextDecoder().decode(data);
  }
  return null;
}

function nativeV4URL(input: string, options: ClientOptions): string {
  const native = options.nativeV4;
  if (native === undefined) return input;
  const family = native.modelFamily === undefined ? "gigaam_v4" : native.modelFamily;
  const head = native.head === undefined ? "rnnt" : native.head;
  if (!["gigaam_v4", "gigaam_multilingual_v2"].includes(family) ||
      ![160, 320, 640].includes(native.futureContextMs) ||
      !["raw", "e2e"].includes(native.transcriptStyle) ||
      !["rnnt", "ctc"].includes(head) ||
      (family === "gigaam_multilingual_v2" && head !== "rnnt") ||
      (family !== "gigaam_multilingual_v2" && native.languageHint !== undefined) ||
      (options.sampleRate !== undefined && options.sampleRate !== 16000) ||
      options.diarization === true || options.endpointSilenceMs !== undefined) {
    throw new Error("gigastt: incompatible native v4 configuration");
  }
  const hint = native.languageHint !== undefined ? languageHintVector(native.languageHint) : undefined;
  if (hint === null) throw new Error("gigastt: invalid Multilingual-v2 language hint");

  const url = new URL(input);
  const selectors = { model_family: family, model_head: head,
    model_precision: "fp32", transcript_style: native.transcriptStyle,
    future_context_ms: String(native.futureContextMs) };
  for (const key of url.searchParams.keys()) {
    if (!Object.hasOwn(selectors, key) && key !== "language_hint") {
      throw new Error(`gigastt: unknown native v4 query field ${key}`);
    }
  }
  for (const [key, value] of Object.entries(selectors)) {
    const previous = url.searchParams.getAll(key);
    if (previous.length > 1 || (previous.length === 1 && previous[0] !== value)) {
      throw new Error(`gigastt: conflicting native v4 query field ${key}`);
    }
    url.searchParams.set(key, value);
  }
  const previousHints = url.searchParams.getAll("language_hint");
  if (previousHints.length > 1 || (previousHints.length === 1 && (
    hint === undefined || !languageHintVector(previousHints[0])?.every((v, i) => v === hint[i])
  ))) {
    throw new Error("gigastt: conflicting native v4 query field language_hint");
  }
  if (native.languageHint !== undefined) {
    url.searchParams.set("language_hint", native.languageHint);
  }
  return url.toString();
}

function matchesNativeV4(
  ready: ReadyMessage, want: NativeV4Options | MultilingualV2NativeOptions,
): boolean {
  const got = ready.native_v4;
  const multilingual = want.modelFamily === "gigaam_multilingual_v2";
  return got !== undefined && got !== null &&
    ready.version === (multilingual ? MULTILINGUAL_V2_NATIVE_PROTOCOL_VERSION : NATIVE_V4_PROTOCOL_VERSION) &&
    ready.sample_rate === 16000 && Array.isArray(ready.supported_rates) &&
    ready.supported_rates.length === 1 && ready.supported_rates[0] === 16000 &&
    got.model_family === (multilingual ? "gigaam_multilingual_v2" : "gigaam_v4") &&
    got.model_head === (want.head ?? "rnnt") && got.model_precision === "fp32" &&
    got.transcript_style === want.transcriptStyle && got.future_context_ms === want.futureContextMs &&
    got.endpoint_mode === "manual" && Number.isInteger(got.max_packet_bytes) &&
    got.max_packet_bytes >= 2 && got.max_packet_bytes <= 32000 &&
    Array.isArray(got.supported_future_context_ms) &&
    got.supported_future_context_ms.length === 3 &&
    [160, 320, 640].every((v, i) => got.supported_future_context_ms[i] === v) &&
    (!multilingual || (
      ready.model === `gigaam-multilingual-v2-rnnt-${want.transcriptStyle}-fp32-streaming` &&
      ready.min_protocol_version === PROTOCOL_VERSION &&
      (ready.diarization === undefined || ready.diarization === false) &&
      matchesLanguageConditioning(got.language_conditioning, want.languageHint)
    ));
}

function nativeV4Mismatch(): ServerError {
  return new ServerError({ code: "native_v4_mismatch", message: "Server did not negotiate the requested native v4 stream" });
}

/**
 * Network-level failures are transient; server errors are transient only
 * when the server attached a retry_after_ms hint (backpressure).
 */
function isTransient(err: unknown): boolean {
  if (isAbortError(err)) return false;
  if (err instanceof ServerError) return err.retryAfterMs !== undefined;
  return true;
}

function abortError(): Error {
  const err = new Error("gigastt: aborted");
  err.name = "AbortError";
  return err;
}

function isAbortError(err: unknown): boolean {
  return err instanceof Error && err.name === "AbortError";
}

/** The Node transport may still be importing when the caller cancels. */
function waitForFactory(factory: Promise<WebSocketFactory>, signal?: AbortSignal) {
  if (!signal) return factory;
  return new Promise<WebSocketFactory>((resolve, reject) => {
    const cancel = () => reject(abortError());
    signal.addEventListener("abort", cancel, { once: true });
    void factory.then(resolve, reject).finally(() => signal.removeEventListener("abort", cancel));
  });
}

/** Sleeps for `ms`, rejecting early if the signal aborts. */
function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted === true) {
      reject(abortError());
      return;
    }
    const timer = setTimeout(() => {
      cleanup();
      resolve();
    }, ms);
    const onAbort = (): void => {
      cleanup();
      reject(abortError());
    };
    const cleanup = (): void => {
      clearTimeout(timer);
      signal?.removeEventListener("abort", onAbort);
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}
