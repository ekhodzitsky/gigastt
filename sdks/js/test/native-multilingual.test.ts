import { expect, it } from "vitest";
import { GigasttClient, MULTILINGUAL_V2_NATIVE_PROTOCOL_VERSION, NATIVE_V4_SUBPROTOCOL } from "../src/index.js";
import type { ClientOptions, MultilingualV2NativeOptions, WebSocketLike } from "../src/index.js";

const tags = [
  "auto", "ru", "en", "kk", "ky", "uz", "be", "fr", "es", "ba", "ka",
  "hy", "ro", "tk", "az", "tg", "de", "it", "nl", "pl", "pt", "tt",
];

function vector(weights: Record<number, number>): number[] {
  return Array.from({ length: 32 }, (_, i) => weights[i] ?? 0);
}

function ready(weights: Record<number, number>) {
  return {
    type: "ready",
    model: "gigaam-multilingual-v2-rnnt-e2e-fp32-streaming",
    version: "1.5",
    sample_rate: 16000,
    supported_rates: [16000],
    min_protocol_version: "1.0",
    native_v4: {
      model_family: "gigaam_multilingual_v2",
      model_head: "rnnt",
      model_precision: "fp32",
      transcript_style: "e2e",
      future_context_ms: 320,
      supported_future_context_ms: [160, 320, 640],
      max_packet_bytes: 32000,
      endpoint_mode: "manual",
      language_conditioning: {
        vector: vector(weights),
        supported_tags: tags,
        alias_kz: "kk",
        detected_language: false,
      },
    },
  };
}

class FakeSocket implements WebSocketLike {
  binaryType = "";
  readyState = 0;
  onopen: WebSocketLike["onopen"] = null;
  onmessage: WebSocketLike["onmessage"] = null;
  onerror: WebSocketLike["onerror"] = null;
  onclose: WebSocketLike["onclose"] = null;
  sent: Array<string | ArrayBufferLike | ArrayBufferView> = [];

  constructor(readonly protocol: string, private readonly reply: unknown) {
    queueMicrotask(() => {
      this.readyState = 1;
      this.onopen?.({});
    });
  }

  send(data: string | ArrayBufferLike | ArrayBufferView): void {
    this.sent.push(data);
    if (typeof data === "string" && JSON.parse(data).type === "configure") {
      queueMicrotask(() => this.onmessage?.({ data: JSON.stringify(this.reply) }));
    }
  }

  emit(message: unknown): void {
    this.onmessage?.({ data: JSON.stringify(message) });
  }

  close(code = 1000): void {
    this.readyState = 3;
    queueMicrotask(() => this.onclose?.({ code, wasClean: code === 1000 }));
  }
}

it("negotiates explicit multilingual v2 native 1.5 and confirms the weighted hint", async () => {
  let socket!: FakeSocket;
  let url = "";
  const options: ClientOptions = {
    nativeV4: {
      modelFamily: "gigaam_multilingual_v2",
      transcriptStyle: "e2e",
      futureContextMs: 320,
      languageHint: "kk-kz-en",
    },
    webSocketFactory: (input: string, protocols?: string[]) => {
      url = input;
      expect(protocols).toEqual([NATIVE_V4_SUBPROTOCOL]);
      socket = new FakeSocket(NATIVE_V4_SUBPROTOCOL, ready({ 2: 0.33333334, 3: 0.6666667 }));
      return socket;
    },
  };
  const client = await GigasttClient.connect("ws://localhost/v1/ws", options);
  try {
    const query = new URL(url).searchParams;
    expect(query.get("model_family")).toBe("gigaam_multilingual_v2");
    expect(query.get("language_hint")).toBe("kk-kz-en");
    expect(JSON.parse(socket.sent[0] as string)).toMatchObject({
      type: "configure", protocol_version: "1.5", language_hint: "kk-kz-en",
    });
    expect(client.ready.version).toBe("1.5");
  } finally {
    client.close();
  }
});

const base: MultilingualV2NativeOptions = {
  modelFamily: "gigaam_multilingual_v2",
  transcriptStyle: "e2e",
  futureContextMs: 320,
};

function transport(replies: unknown[], protocol = NATIVE_V4_SUBPROTOCOL) {
  const sockets: FakeSocket[] = [];
  const urls: URL[] = [];
  const factory = (input: string, protocols?: string[]) => {
    expect(protocols).toEqual([NATIVE_V4_SUBPROTOCOL]);
    urls.push(new URL(input));
    const socket = new FakeSocket(protocol, replies[sockets.length]);
    sockets.push(socket);
    return socket;
  };
  return { sockets, urls, factory };
}

const serverURL = "ws://localhost/v1/ws";

it.each(tags.map((tag, i) => [tag, i] as const))("accepts model-vector tag %s", async (tag, slot) => {
  const t = transport([ready({ [slot]: 1 })]);
  const client = await GigasttClient.connect(serverURL, {
    nativeV4: { ...base, languageHint: tag },
    webSocketFactory: t.factory,
  });
  try {
    expect(t.urls[0]?.searchParams.get("language_hint")).toBe(tag);
    const capability = client.ready.native_v4;
    expect(capability?.model_family).toBe("gigaam_multilingual_v2");
    if (capability?.model_family === "gigaam_multilingual_v2") {
      expect(capability.language_conditioning.vector).toEqual(vector({ [slot]: 1 }));
      expect(capability.language_conditioning.detected_language).toBe(false);
    }
  } finally { client.close(); }
});

it.each([
  ["KZ", { 3: 1 }],
  [" RU-RU-en ", { 1: 0.5, 2: 0.5 }],
  ["ru -ru-en", { 1: 0.6666667, 2: 0.33333334 }],
  ["ru-\tru-en", { 1: 0.6666667, 2: 0.33333334 }],
  ["\u0085RU-RU-en\u0085", { 1: 0.5, 2: 0.5 }],
  ["auto-ru", { 0: 0.5, 1: 0.5 }],
  ["ru-".repeat(42) + "ru", { 1: 1 }],
] as const)("matches exact author hint semantics for %j", async (hint, weights) => {
  const t = transport([ready(weights)]);
  const client = await GigasttClient.connect(serverURL, {
    nativeV4: { ...base, languageHint: hint },
    webSocketFactory: t.factory,
  });
  try {
    expect(t.urls[0]?.searchParams.get("language_hint")).toBe(hint);
    expect(JSON.parse(t.sockets[0]?.sent[0] as string).language_hint).toBe(hint);
  } finally { client.close(); }
});

it("distinguishes omitted server default from explicit auto and semantically equivalent URL hints", async () => {
  const omitted = transport([ready({ 1: 0.6666667, 2: 0.33333334 })]);
  const defaultClient = await GigasttClient.connect(serverURL, { nativeV4: base, webSocketFactory: omitted.factory });
  try {
    expect(omitted.urls[0]?.searchParams.has("language_hint")).toBe(false);
    expect(JSON.parse(omitted.sockets[0]?.sent[0] as string)).not.toHaveProperty("language_hint");
  } finally { defaultClient.close(); }

  const auto = transport([ready({ 1: 1 })]);
  await expect(GigasttClient.connect(serverURL, {
    nativeV4: { ...base, languageHint: "auto" }, webSocketFactory: auto.factory,
  })).rejects.toMatchObject({ code: "native_v4_mismatch" });

  const mixed = transport([ready({ 2: 0.33333334, 3: 0.6666667 })]);
  const client = await GigasttClient.connect(serverURL + "?language_hint=EN-kz-kk", {
    nativeV4: { ...base, languageHint: "kk-kz-en" }, webSocketFactory: mixed.factory,
  });
  try {
    expect(mixed.urls[0]?.searchParams.getAll("language_hint")).toEqual(["kk-kz-en"]);
    expect(JSON.parse(mixed.sockets[0]?.sent[0] as string).language_hint).toBe("kk-kz-en");
  } finally { client.close(); }
});

it.each([
  "", "-ru", "ru-", "ru--en", "zz", "en-US", "ру", "\ufeffru",
  "ru-\u0085en", "ru-".repeat(43) + "ru",
])("rejects invalid hint %j before dialing", async (languageHint) => {
  const t = transport([]);
  await expect(GigasttClient.connect(serverURL, {
    nativeV4: { ...base, languageHint }, webSocketFactory: t.factory,
  })).rejects.toThrow("invalid Multilingual-v2 language hint");
  expect(t.sockets).toHaveLength(0);
});

it.each([
  "?language_hint=en",
  "?language_hint=ru&language_hint=ru",
  "?language_hint=zz",
  "?model_family=gigaam_v4",
  "?model_head=rnnt&model_head=rnnt",
  "?model_precision=int8",
  "?future_context_ms=640",
  "?unknown=1",
])("rejects conflicting, duplicate or unknown native query %s", async (query) => {
  const t = transport([]);
  await expect(GigasttClient.connect(serverURL + query, {
    nativeV4: { ...base, languageHint: "ru" }, webSocketFactory: t.factory,
  })).rejects.toThrow(/native v4 query field/);
  expect(t.sockets).toHaveLength(0);
});

it("rejects accidental cross-family settings and explicit URL hint without opt-in option", async () => {
  const t = transport([]);
  const invalid: unknown[] = [
    { ...base, head: "ctc" },
    { ...base, modelFamily: "gigaam_v4", languageHint: "ru" },
    { futureContextMs: 320, transcriptStyle: "raw", languageHint: "ru" },
    { ...base, modelFamily: "gigaam_v3" },
  ];
  for (const nativeV4 of invalid) {
    await expect(GigasttClient.connect(serverURL, {
      nativeV4: nativeV4 as ClientOptions["nativeV4"], webSocketFactory: t.factory,
    })).rejects.toThrow("incompatible native v4 configuration");
  }
  for (const options of [{ sampleRate: 8000 }, { diarization: true }, { endpointSilenceMs: 500 }]) {
    await expect(GigasttClient.connect(serverURL, { nativeV4: base, ...options, webSocketFactory: t.factory }))
      .rejects.toThrow("incompatible native v4 configuration");
  }
  await expect(GigasttClient.connect(serverURL + "?language_hint=auto", {
    nativeV4: base, webSocketFactory: t.factory,
  })).rejects.toThrow("conflicting native v4 query field language_hint");
  expect(t.sockets).toHaveLength(0);
});

it.each([
  ["version", { version: "1.4" }],
  ["sample rate", { sample_rate: 48000 }],
  ["supported rates", { supported_rates: [16000, 48000] }],
  ["minimum version", { min_protocol_version: "1.1" }],
  ["missing minimum version", { min_protocol_version: undefined }],
  ["diarization", { diarization: true }],
  ["malformed diarization", { diarization: "false" }],
  ["model", { model: "gigaam-v4-rnnt-e2e-fp32-streaming" }],
  ["missing capability", { native_v4: null }],
] as const)("rejects mismatched Ready %s before exposing the connection", async (_, delta) => {
  const t = transport([{ ...ready({ 1: 1 }), ...delta }]);
  await expect(GigasttClient.connect(serverURL, {
    nativeV4: { ...base, languageHint: "ru" }, webSocketFactory: t.factory,
  })).rejects.toMatchObject({ code: "native_v4_mismatch" });
  expect(t.sockets[0]?.readyState).toBe(3);
  expect(t.sockets[0]?.sent).toHaveLength(1);
});

it.each([
  { model_family: "gigaam_v4" }, { model_head: "ctc" }, { model_precision: "int8" },
  { transcript_style: "raw" }, { future_context_ms: 640 }, { endpoint_mode: "auto" },
  { max_packet_bytes: 32002 }, { max_packet_bytes: 1 }, { max_packet_bytes: 2.5 },
  { supported_future_context_ms: [160, 640, 320] }, { language_conditioning: null },
])("rejects mismatched native capability %j", async (delta) => {
  const good = ready({ 1: 1 });
  const t = transport([{ ...good, native_v4: { ...good.native_v4, ...delta } }]);
  await expect(GigasttClient.connect(serverURL, {
    nativeV4: base, webSocketFactory: t.factory,
  })).rejects.toMatchObject({ code: "native_v4_mismatch" });
  expect(t.sockets[0]?.readyState).toBe(3);
  expect(t.sockets[0]?.sent).toHaveLength(1);
});

it.each([
  { vector: [1] }, { vector: vector({ 1: 0.9 }) },
  { vector: vector({ 1: 0.5, 22: 0.5 }) },
  { vector: vector({ 1: 1.25, 2: -0.25 }) },
  { vector: vector({ 1: Number.NaN }) },
  { vector: vector({ 1: Number.POSITIVE_INFINITY }) },
  { vector: [...vector({ 1: 1 }).slice(0, 31), "0"] },
  { vector: vector({ 1: 1, 31: 1e-50 }) },
  { vector: vector({ 1: 1, 2: 1e-50 }) },
  { supported_tags: tags.slice(1) },
  { supported_tags: [...tags.slice(0, -1), "ru"] },
  { supported_tags: [...tags].reverse() },
  { alias_kz: "kz" }, { detected_language: true }, { detected_language: null },
])("rejects invalid default-hint conditioning metadata %j", async (delta) => {
  const good = ready({ 1: 1 });
  const t = transport([{ ...good, native_v4: { ...good.native_v4,
    language_conditioning: { ...good.native_v4.language_conditioning, ...delta },
  } }]);
  await expect(GigasttClient.connect(serverURL, {
    nativeV4: base, webSocketFactory: t.factory,
  })).rejects.toMatchObject({ code: "native_v4_mismatch" });
  expect(t.sockets[0]?.sent).toHaveLength(1);
});

it("rejects wrong subprotocol, preserves typed server errors and rejects malformed pre-ready errors without retry", async () => {
  const wrong = transport([ready({ 0: 1 })], "wrong-subprotocol");
  await expect(GigasttClient.connect(serverURL, {
    nativeV4: base, webSocketFactory: wrong.factory,
  })).rejects.toMatchObject({ code: "native_v4_mismatch" });
  expect(wrong.sockets[0]?.sent).toHaveLength(0);

  const err = transport([{ type: "error", code: "invalid_language_hint", message: "invalid hint" }]);
  await expect(GigasttClient.connect(serverURL, {
    nativeV4: base, webSocketFactory: err.factory,
  })).rejects.toMatchObject({ code: "invalid_language_hint" });

  const malformed = transport([{ type: "error", code: "timeout", message: "bad", retry_after_ms: "0" }]);
  await expect(GigasttClient.connect(serverURL, {
    nativeV4: base, webSocketFactory: malformed.factory,
    reconnect: { minDelayMs: 1, maxAttempts: 1 },
  })).rejects.toMatchObject({ code: "native_v4_mismatch" });
  expect(malformed.sockets).toHaveLength(1);
});

it("reconnects with the original hint and bounds PCM before normal Stop", async () => {
  const first = ready({ 1: 1 });
  const t = transport([first, first]);
  const selection = { ...base, languageHint: "ru" };
  let count = 0;
  let reconnected!: () => void;
  const reconnect = new Promise<void>((resolve) => { reconnected = resolve; });
  let closed!: (intentional: boolean) => void;
  const close = new Promise<boolean>((resolve) => { closed = resolve; });
  const client = await GigasttClient.connect(serverURL, {
    nativeV4: selection, webSocketFactory: t.factory,
    reconnect: { minDelayMs: 1, maxAttempts: 1 },
    handlers: {
      onReady: () => { if (++count === 2) reconnected(); },
      onClose: (info) => closed(info.intentional),
    },
  });
  try {
    selection.languageHint = "en";
    t.sockets[0]?.close(1006);
    await reconnect;
    expect(t.urls.map((url) => url.searchParams.get("language_hint"))).toEqual(["ru", "ru"]);
    expect(t.sockets.map((socket) => JSON.parse(socket.sent[0] as string).language_hint)).toEqual(["ru", "ru"]);
    for (const size of [0, 1, 32001, 32002]) {
      expect(() => client.sendPCM(new Uint8Array(size))).toThrow("PCM16");
    }
    client.sendPCM(new Uint8Array(2));
    client.sendPCM(new Uint8Array(32000));
    client.stop();
    expect(t.sockets[1]?.sent.map((frame) => typeof frame === "string" ? JSON.parse(frame).type : frame.byteLength))
      .toEqual(["configure", 2, 32000, "stop"]);
    t.sockets[1]?.emit({ type: "final", is_final: true, speech_final: true,
      endpoint_reason: "stop", text: "да", timestamp: 1,
      native_delta: { packet_one_based: 3, samples: 16001, encoded_frames: 0, text: "да", words: [], tokens: [] },
    });
    t.sockets[1]?.close(1000);
    expect(await close).toBe(true);
    expect(t.sockets).toHaveLength(2);
  } finally { client.close(); }
});

it("keeps legacy native v4 1.4 selection and protocol constant unchanged", async () => {
  expect(MULTILINGUAL_V2_NATIVE_PROTOCOL_VERSION).toBe("1.5");
  const ml = ready({ 0: 1 });
  const { language_conditioning: _, ...unconditioned } = ml.native_v4;
  const t = transport([{ ...ml, version: "1.4", model: "gigaam-v4-rnnt-e2e-fp32-streaming",
    native_v4: { ...unconditioned, model_family: "gigaam_v4" },
  }]);
  const client = await GigasttClient.connect(serverURL, {
    nativeV4: { modelFamily: "gigaam_v4", transcriptStyle: "e2e", futureContextMs: 320 },
    webSocketFactory: t.factory,
  });
  try {
    expect(t.urls[0]?.searchParams.has("language_hint")).toBe(false);
    expect(JSON.parse(t.sockets[0]?.sent[0] as string)).toEqual({
      type: "configure", protocol_version: "1.4", sample_rate: 16000,
      transcript_style: "e2e", future_context_ms: 320,
    });
  } finally { client.close(); }
});

it.each([
  ["raw", 160], ["raw", 320], ["raw", 640],
  ["e2e", 160], ["e2e", 320], ["e2e", 640],
] as const)("negotiates exact %s/%d profile and honors small packet cap", async (transcriptStyle, futureContextMs) => {
  const good = ready({ 1: 1 });
  const t = transport([{
    ...good,
    model: `gigaam-multilingual-v2-rnnt-${transcriptStyle}-fp32-streaming`,
    native_v4: { ...good.native_v4, transcript_style: transcriptStyle,
      future_context_ms: futureContextMs, max_packet_bytes: 3 },
  }]);
  const client = await GigasttClient.connect(serverURL, {
    nativeV4: { ...base, head: "rnnt", transcriptStyle, futureContextMs, languageHint: "ru" },
    webSocketFactory: t.factory,
  });
  try {
    expect(t.urls[0]?.searchParams.get("future_context_ms")).toBe(String(futureContextMs));
    expect(JSON.parse(t.sockets[0]?.sent[0] as string)).toMatchObject({
      protocol_version: "1.5", transcript_style: transcriptStyle,
      future_context_ms: futureContextMs, sample_rate: 16000, language_hint: "ru",
    });
    expect(() => client.sendPCM(new Uint8Array(3))).toThrow("PCM16");
    expect(() => client.sendPCM(new Uint8Array(4))).toThrow("PCM16");
    client.sendPCM(new Uint8Array(2));
    expect(t.sockets[0]?.sent).toHaveLength(2);
  } finally { client.close(); }
});
