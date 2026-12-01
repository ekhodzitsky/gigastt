import { readFile } from "node:fs/promises";
import { describe, expect, it } from "vitest";
import { GigasttClient } from "../src/index.js";
import type { CloseInfo, Transcript } from "../src/index.js";

// Live-server integration test. Skipped unless GIGASTT_TEST_WS_URL points at
// a running gigastt server (which requires the INT8 model, ~225 MB):
//
//   cargo run --release -- serve   # in the repository root
//   GIGASTT_TEST_WS_URL=ws://127.0.0.1:9876/v1/ws npx vitest run test/live.test.ts

const LIVE_URL = process.env.GIGASTT_TEST_WS_URL;

/** Generates `seconds` of a 440 Hz sine tone as 16 kHz PCM16 frames (20 ms). */
function* sineFrames(seconds: number): Generator<Uint8Array> {
  const rate = 16_000;
  const frameSamples = rate / 50;
  const totalFrames = seconds * 50;
  for (let i = 0; i < totalFrames; i++) {
    const frame = new Int16Array(frameSamples);
    for (let j = 0; j < frameSamples; j++) {
      frame[j] = Math.round(
        12_000 * Math.sin((2 * Math.PI * 440 * (i * frameSamples + j)) / rate),
      );
    }
    yield new Uint8Array(frame.buffer);
  }
}

describe("GigasttClient against a live server", () => {
  it.skipIf(LIVE_URL === undefined)(
    "completes a ready -> audio -> stop -> final session",
    async () => {
      const finals: Transcript[] = [];
      const errors: string[] = [];

      let resolveFinal!: () => void;
      const finalPromise = new Promise<void>((resolve) => {
        resolveFinal = resolve;
      });

      const client = await GigasttClient.connect(LIVE_URL as string, {
        sampleRate: 16_000,
        handlers: {
          onFinal: (t) => {
            finals.push(t);
            resolveFinal();
          },
          onError: (e) => errors.push(`${e.code}: ${e.message}`),
        },
      });

      expect(client.ready.model).not.toBe("");

      for (const frame of sineFrames(2)) {
        client.sendPCM(frame);
        await new Promise((resolve) => setTimeout(resolve, 10));
      }
      client.stop();

      await Promise.race([
        finalPromise,
        new Promise((_, reject) =>
          setTimeout(() => reject(new Error("no final within 30s")), 30_000),
        ),
      ]);

      expect(errors).toEqual([]);
      expect(finals.length).toBeGreaterThanOrEqual(1);
      expect(finals.at(-1)?.is_final).toBe(true);

      client.close();
    },
    45_000,
  );
});

const multilingualUrl = process.env.GIGASTT_TEST_MULTILINGUAL_V2_WS_URL;
const multilingualPcm = process.env.GIGASTT_TEST_MULTILINGUAL_V2_PCM;

it.skipIf(!multilingualUrl && !multilingualPcm)(
  "completes a live Multilingual-v2 session",
  async () => {
    if (!multilingualUrl || !multilingualPcm) {
      throw new Error("set both GIGASTT_TEST_MULTILINGUAL_V2_WS_URL and GIGASTT_TEST_MULTILINGUAL_V2_PCM");
    }
    const pcm = await readFile(multilingualPcm);
    if (!pcm.length || pcm.length % 2 !== 0) {
      throw new Error("expected nonempty headerless mono PCM16LE speech at 16000 Hz (whole samples)");
    }

    const signal = AbortSignal.timeout(30_000);
    const finals: Transcript[] = [];
    const errors: string[] = [];
    let onClose!: (info: CloseInfo) => void;
    const closed = new Promise<CloseInfo>((resolve) => { onClose = resolve; });
    const client = await GigasttClient.connect(multilingualUrl, {
      sampleRate: 16_000,
      nativeV4: { modelFamily: "gigaam_multilingual_v2", transcriptStyle: "raw", futureContextMs: 320, languageHint: "ru" },
      signal,
      handlers: { onFinal: f => finals.push(f), onError: e => errors.push(e.message), onClose },
    });
    try {
      expect(client.ready.version).toBe("1.5");
      const native = client.ready.native_v4;
      if (native?.model_family !== "gigaam_multilingual_v2") throw new Error("unexpected Multilingual-v2 Ready");
      expect(native.language_conditioning.vector).toEqual([0, 1, ...Array(30).fill(0)]);
      const packetBytes = Math.floor(Math.min(6400, native.max_packet_bytes) / 2) * 2;
      for (let i = 0; i < pcm.length; i += packetBytes) client.sendPCM(pcm.subarray(i, i + packetBytes));
      client.stop();
      const close = await closed;
      expect(signal.aborted).toBe(false);
      expect(close.intentional).toBe(true);
      expect(close.error).toBeUndefined();
      expect(errors).toEqual([]);
      expect(finals).toHaveLength(1);
      expect(finals[0]).toMatchObject({ is_final: true, endpoint_reason: "stop" });
      expect(finals[0]?.text.trim()).not.toBe("");
      console.log("Multilingual-v2 Stop Final:", finals[0]?.text);
    } finally {
      client.close();
    }
  },
  45_000,
);
