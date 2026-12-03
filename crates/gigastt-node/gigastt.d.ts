/** A recognized word with timing, confidence, and optional speaker label. */
export interface Word {
  text: string
  startS: number
  endS: number
  confidence: number
  speaker?: number
}

/** A transcript segment (interim or final) with its words. */
export interface TranscriptSegment {
  text: string
  words: Array<Word>
  isFinal: boolean
}

/** The full result of transcribing a file. */
export interface Transcript {
  text: string
  words: Array<Word>
  durationS: number
}

/**
 * On-device speech-recognition engine. Loads the GigaAM v3 model from a
 * side-loaded directory. Thread-safe; share one instance across streams.
 */
export declare class Engine {
  /** Load the model from `modelDir` with an optional session-pool size. */
  constructor(modelDir: string, poolSize?: number | undefined | null)
  /** Transcribe an audio file (WAV / MP3 / M4A / OGG / FLAC) to text + timings. */
  transcribeFile(path: string): Promise<Transcript>
}

/** A streaming transcription session bound to an {@link Engine}. */
export declare class Stream {
  constructor(engine: Engine)
  /** Feed little-endian mono PCM16; `sampleRate` is resampled to 16 kHz. */
  processChunk(pcm16: Uint8Array, sampleRate: number): Promise<Array<TranscriptSegment>>
  /** Flush buffered audio and return any final segment(s). */
  flush(): Promise<Array<TranscriptSegment>>
}

/**
 * An emitted SentencePiece token (RNNT) or a collapsed character (CTC).
 * Confidence is an uncalibrated model score.
 */
export interface V4Token {
  id: number
  frame: number
  confidence: number
}

/** A separate whole-context v4 result with literal text and timed word groups. */
export interface V4Transcript {
  style: 'raw' | 'e2e'
  text: string
  words: Array<Word>
  tokens: Array<V4Token>
  durationS: number
  confidence?: number
}

/** Reports whether the local native addon has the optional v4 backend. */
export declare function v4Supported(): boolean

/** Local FP32 CPU v4 full-context engine; no streaming or model download. */
export declare class V4Engine {
  /** Load bilingual RNNT. Requires a GNU Linux x86-64 addon built with v4-mkl. */
  constructor(packDir: string, mklRuntimeDir: string, style: 'raw' | 'e2e')
  /** Load bilingual CTC from its explicit local pack and MKL runtime. */
  static loadCtc(packDir: string, mklRuntimeDir: string, style: 'raw' | 'e2e'): V4Engine
  /** Load Multilingual-v2 RNNT. The fixed language hint defaults to 'auto'. */
  static loadMultilingualV2(
    packDir: string,
    mklRuntimeDir: string,
    style: 'raw' | 'e2e',
    languageHint?: string | undefined | null,
  ): V4Engine
  /** Native mono file decode; at most 30 seconds, with no implicit chunking. */
  transcribeFile(path: string): Promise<V4Transcript>
}
