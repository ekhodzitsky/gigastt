import { describe, expect, it } from "vitest";
import { GigasttClient } from "../src/index.js";
import type { CloseInfo, Transcript, WebSocketLike } from "../src/index.js";

class FakeSocket implements WebSocketLike {
  binaryType = "arraybuffer";
  readyState = 1;
  onopen: WebSocketLike["onopen"] = null;
  onmessage: WebSocketLike["onmessage"] = null;
  onerror: WebSocketLike["onerror"] = null;
  onclose: WebSocketLike["onclose"] = null;
  stopCount = 0;
  throwOnStop = false;
  closeDuringWrite = false;
  constructor(private readonly version: string) { queueMicrotask(() => this.onopen?.({})); }
  send(data: string | ArrayBufferLike | ArrayBufferView): void {
    if (typeof data !== "string") return;
    const message = JSON.parse(data) as { type: string };
    if (message.type === "configure") {
      queueMicrotask(() => this.message({ type: "ready", model: "test", sample_rate: 16000, version: this.version }));
    } else if (message.type === "stop") {
      this.stopCount++;
      if (this.closeDuringWrite) { this.message(final("stop")); this.close(); }
      if (this.throwOnStop) throw new Error("write failed");
    }
  }
  message(data: unknown): void { this.onmessage?.({ data: JSON.stringify(data) }); }
  close(code = 1000, reason = "finished"): void {
    this.readyState = 3;
    this.onclose?.({ code, reason });
  }
}

const final = (reason?: string) => ({
  type: "final", text: "done", is_final: true, timestamp: 1, words: [],
  ...(reason !== undefined ? { endpoint_reason: reason } : {}),
});

async function setup(version: string, signal?: AbortSignal) {
  const sockets: FakeSocket[] = [];
  const closed: CloseInfo[] = [];
  const finals: Transcript[] = [];
  const ready: string[] = [];
  const client = await GigasttClient.connect("ws://test.invalid", {
    webSocketFactory: () => { const ws = new FakeSocket(version); sockets.push(ws); return ws; },
    reconnect: { minDelayMs: 1, maxDelayMs: 1, maxAttempts: 2 },
    signal,
    handlers: { onClose: (c) => closed.push(c), onFinal: (f) => finals.push(f), onReady: (r) => ready.push(r.version) },
  });
  return { client, sockets, closed, finals, ready };
}

describe("Stop completion", () => {
  const cases = [
    { name: "missing final", version: "1.3", messages: [], code: 1000, success: false },
    { name: "server error overrides final", version: "1.3", messages: [final("stop"), { type: "error", code: "inference_error", message: "failed" }], code: 1000, success: false },
    { name: "earlier automatic final", version: "1.3", before: true, messages: [], code: 1000, success: false },
    { name: "late automatic final", version: "1.3", messages: [final("blank")], code: 1000, success: false },
    { name: "malformed final", version: "1.3", messages: [{ type: "final", is_final: true, endpoint_reason: "stop" }], code: 1000, success: false },
    { name: "legacy truncated without reason", version: "1.2", messages: [{ ...final(), truncated: true }], code: 1006, success: false },
    { name: "native truncated", version: "1.4", messages: [{ ...final("stop"), truncated: true }], code: 1000, success: false },
    { name: "explicitly complete", version: "1.3", messages: [{ ...final("stop"), truncated: false }], code: 1000, success: true },
    { name: "nonfinal", version: "1.3", messages: [{ ...final("stop"), is_final: false }], code: 1000, success: false },
    { name: "malformed error overrides", version: "1.3", messages: [{ type: "error", message: 123 }, final("stop")], code: 1000, success: false },
    { name: "null reason legacy", version: "1.0", messages: [{ ...final(), endpoint_reason: null }], code: 1000, success: false },
    { name: "modern missing reason", version: "1.3", messages: [final()], code: 1000, success: false },
    { name: "legacy current", version: "1.3", messages: [final("stop")], code: 1000, success: true },
    { name: "native", version: "1.4", messages: [final("stop")], code: 1000, success: true },
    { name: "conditioned", version: "1.5", messages: [final("stop")], code: 1000, success: true },
    { name: "old close after acknowledged Stop", version: "1.3", messages: [final("stop")], code: 1006, success: true },
    { name: "native abnormal", version: "1.4", messages: [final("stop")], code: 1006, success: false },
    { name: "legacy 1.0 compatibility", version: "1.0", messages: [final()], code: 1006, success: true },
    { name: "legacy 1.1 compatibility", version: "1.1", messages: [final()], code: 1000, success: true },
    { name: "legacy 1.2 compatibility", version: "1.2", messages: [final()], code: 1000, success: true },
    { name: "unknown dialect", version: "1.9", messages: [final()], code: 1000, success: false },
    { name: "old explicit auto", version: "1.2", messages: [final("vad")], code: 1000, success: false },
    { name: "duplicate final", version: "1.3", messages: [final("stop"), final("stop")], code: 1000, success: true },
  ];
  for (const c of cases) it(c.name, async () => {
    const { client, sockets, closed, finals } = await setup(c.version);
    const ws = sockets[0]!;
    if (c.before) ws.message(final("blank"));
    client.stop();
    for (const message of c.messages) ws.message(message);
    ws.close(c.code, c.code === 1006 ? "" : "finished");
    expect(closed).toHaveLength(1);
    expect(closed[0]!.intentional).toBe(c.success);
    expect(closed[0]!.error === undefined).toBe(c.success);
    expect(sockets).toHaveLength(1);
    if (c.name === "duplicate final") expect(finals).toHaveLength(2);
  });

  for (const code of [1000, 1006, 1008]) it(`delivers interrupted text without confirming Stop on ${code}`, async () => {
    const { client, sockets, closed, finals } = await setup("1.3");
    const ws = sockets[0]!;
    client.stop();
    ws.message({ ...final("stop"), text: "сколько будет", truncated: true });
    if (code === 1008) ws.message({ type: "error", code: "max_session_duration_exceeded", message: "cap" });
    ws.close(code);
    expect(finals).toHaveLength(1);
    expect(finals[0]?.truncated).toBe(true);
    expect(finals[0]?.text).toBe("сколько будет");
    expect(closed).toEqual([{ intentional: false, error: expect.any(Error) }]);
    if (code === 1008) expect(closed[0]?.error).toMatchObject({ code: "max_session_duration_exceeded" });
    expect(sockets).toHaveLength(1);
  });

  it.each([null, 0, "false"])("ignores malformed truncated flag %j", async (truncated) => {
    const { client, sockets, closed, finals } = await setup("1.3");
    client.stop();
    sockets[0]!.message({ ...final("stop"), truncated });
    sockets[0]!.close();
    expect(finals).toHaveLength(0);
    expect(closed[0]?.intentional).toBe(false);
  });

  it("failed Stop write terminates without reconnect", async () => {
    const { client, sockets, closed } = await setup("1.3");
    sockets[0]!.throwOnStop = true;
    expect(() => client.stop()).toThrow("write failed");
    expect(closed).toHaveLength(1);
    expect(closed[0]!.intentional).toBe(false);
    expect(closed[0]!.error).toBeDefined();
    expect(sockets).toHaveLength(1);
  });

  it("synchronous close during send cannot mask failed write", async () => {
    const { client, sockets, closed } = await setup("1.3");
    const ws = sockets[0]!;
    ws.closeDuringWrite = true;
    ws.throwOnStop = true;
    expect(() => client.stop()).toThrow("write failed");
    expect(closed).toHaveLength(1);
    expect(closed[0]!.intentional).toBe(false);
    expect(closed[0]!.error).toBeDefined();
  });

  it("duplicate Stop sends once and late events do not revive completion", async () => {
    const { client, sockets, closed, finals } = await setup("1.3");
    const ws = sockets[0]!;
    client.stop();
    client.stop();
    expect(ws.stopCount).toBe(1);
    ws.message(final("stop"));
    ws.close();
    ws.message(final("stop"));
    ws.close();
    expect(finals).toHaveLength(1);
    expect(closed).toHaveLength(1);
    expect(closed[0]!.intentional).toBe(true);
  });

  for (const abort of [false, true]) it(abort ? "manual abort during Stop" : "manual close during Stop", async () => {
    const controller = new AbortController();
    const { client, sockets, closed } = await setup("1.3", controller.signal);
    client.stop();
    if (abort) controller.abort(); else client.close();
    sockets[0]!.close();
    expect(closed).toEqual([{ intentional: true }]);
  });

  it("ignores late events from an old socket after reconnect", async () => {
    const { client, sockets, closed, finals, ready } = await setup("1.3");
    const old = sockets[0]!;
    old.close(1006);
    expect(() => client.stop()).toThrow("reconnecting");
    await new Promise<void>((resolve) => setTimeout(resolve, 10));
    expect(ready).toHaveLength(2);
    client.stop();
    old.message(final("stop"));
    old.close(1006);
    expect(closed).toHaveLength(0);
    expect(finals).toHaveLength(0);
    sockets[1]!.message(final("stop"));
    sockets[1]!.close();
    expect(closed).toEqual([{ intentional: true }]);
    expect(sockets).toHaveLength(2);
  });

  it("does not reopen a socket after abort during reconnect", async () => {
    const controller = new AbortController();
    const { sockets, closed, ready } = await setup("1.3", controller.signal);
    sockets[0]!.close(1006);
    controller.abort();
    await new Promise<void>((resolve) => setTimeout(resolve, 0));
    expect(sockets).toHaveLength(1);
    expect(ready).toEqual(["1.3"]);
    expect(closed).toEqual([{ intentional: true }]);
  });
});
