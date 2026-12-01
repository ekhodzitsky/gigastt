import { MULTILINGUAL_V2_LANGUAGE_TAGS } from "./types.js";

// Rust str::trim uses Unicode White_Space (unlike JS String.trim, which also
// trims the BOM and not U+0085). The server checks ASCII after the whole trim.
const trim = (value: string): string => value.replace(/^\p{White_Space}+|\p{White_Space}+$/gu, "");

/** Mirror the server's LanguageHint parser and exact float32 vector. */
export function languageHintVector(value: unknown): number[] | null {
  if (typeof value !== "string") return null;
  const hint = trim(value);
  if (hint.length === 0 || hint.length > 128 || /[^\x00-\x7f]/.test(hint)) return null;

  // Deduplicate raw lower-case spellings BEFORE trimming individual codes
  // or expanding the kz alias; distinct spellings can add to one slot.
  const codes = new Set(hint.toLowerCase().split("-"));
  const counts = Array<number>(32).fill(0);
  for (const raw of codes) {
    const code = trim(raw);
    const slot = MULTILINGUAL_V2_LANGUAGE_TAGS.findIndex((tag) => tag === (code === "kz" ? "kk" : code));
    if (slot < 0) return null;
    counts[slot] = (counts[slot] ?? 0) + 1;
  }
  return counts.map((count) => Math.fround(count / codes.size));
}

/**
 * Validate metadata even when the startup hint was omitted. JSON encodes
 * f32 values as short decimal numbers, so compare their round-tripped bits.
 */
export function matchesLanguageConditioning(value: unknown, hint?: string): boolean {
  if (value === null || typeof value !== "object") return false;
  const got = value as Record<string, unknown>;
  if (!Array.isArray(got.vector) || got.vector.length !== 32 ||
      !Array.isArray(got.supported_tags) ||
      got.supported_tags.length !== MULTILINGUAL_V2_LANGUAGE_TAGS.length ||
      !MULTILINGUAL_V2_LANGUAGE_TAGS.every((tag, i) => (got.supported_tags as unknown[])[i] === tag) ||
      got.alias_kz !== "kk" || got.detected_language !== false) return false;

  const expected = hint === undefined ? undefined : languageHintVector(hint);
  if (expected === null) return false;
  let sum = 0;
  for (const [i, value] of got.vector.entries()) {
    if (typeof value !== "number" || !Number.isFinite(value) ||
        value < 0 || value > 1 || Object.is(value, -0)) return false;
    const weight = Math.fround(value);
    if ((i >= MULTILINGUAL_V2_LANGUAGE_TAGS.length && value !== 0) ||
        (value !== 0 && weight === 0) ||
        (expected !== undefined && weight !== expected[i])) return false;
    sum += weight;
  }
  // Each nonnegative count/total is rounded to f32 once. Relative rounding
  // error <= 2^-24, and the exact rational weights sum to one.
  return Math.abs(sum - 1) <= 2 ** -24 + Number.EPSILON * 32;
}
