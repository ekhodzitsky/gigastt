//! Private to both the CLI and library targets. Only the server re-exports these conversions.
use gigastt_core::inference::{
    TranscribeResult, WordInfo,
    v4::{V4CtcTranscription, V4Transcription},
};

/// Preserve the complete SentencePiece text and author word groups.
pub fn v4_result(r: V4Transcription) -> TranscribeResult {
    transcript(r.text, r.words, r.duration_s, r.confidence)
}

/// Preserve CTC's literal output, including spaces between words.
pub fn v4_ctc_result(r: V4CtcTranscription) -> TranscribeResult {
    transcript(r.text, r.words, r.duration_s, r.confidence)
}

fn transcript(
    text: String,
    words: Vec<WordInfo>,
    duration_s: f64,
    confidence: Option<f32>,
) -> TranscribeResult {
    TranscribeResult {
        text,
        words,
        duration_s,
        confidence,
    }
}
