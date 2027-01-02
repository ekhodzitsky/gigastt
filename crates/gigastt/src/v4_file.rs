//! Private to both the CLI and library targets. Only the server re-exports these conversions.
use gigastt_core::inference::{
    TranscribeResult,
    v4::{V4CtcTranscription, V4Transcription},
};

/// The legacy response envelope is a transport shape, not a legacy inference
/// path. Preserve the complete SentencePiece text and author word groups.
pub fn v4_result(result: V4Transcription) -> TranscribeResult {
    TranscribeResult {
        text: result.text,
        words: result.words,
        duration_s: result.duration_s,
        confidence: result.confidence,
    }
}

/// Preserve CTC's literal output while using the existing file response envelope.
pub fn v4_ctc_result(result: V4CtcTranscription) -> TranscribeResult {
    TranscribeResult {
        text: result.text,
        words: result.words,
        duration_s: result.duration_s,
        confidence: result.confidence,
    }
}
