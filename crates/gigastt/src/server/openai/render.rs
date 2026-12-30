//! Buffered OpenAI transcription responses and caption formats.

use super::{OpenAIResponseFormat, OpenAITranscriptionOptions, normalize_language};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Json, Response};
use gigastt_core::export::{RenderOpts, to_srt, to_transcript_segments, to_vtt};
use gigastt_core::inference::{TranscribeResult, WordInfo};
use serde::Serialize;

/// Default JSON body: `{"text":"..."}`.
#[derive(Debug, Serialize, PartialEq, Eq)]
pub struct OpenAIJsonResponse {
    pub text: String,
}

/// One word in OpenAI `verbose_json.words[]`.
#[derive(Debug, Serialize)]
pub struct OpenAIWord {
    pub word: String,
    pub start: f64,
    pub end: f64,
}

/// One segment in OpenAI `verbose_json.segments[]` (Whisper-compatible fields
/// clients commonly read: `id`, `start`, `end`, `text`. Extra Whisper-only
/// fields are filled with stable zeros so typed clients do not break).
#[derive(Debug, Serialize)]
pub struct OpenAISegment {
    pub id: u32,
    pub seek: u32,
    pub start: f64,
    pub end: f64,
    pub text: String,
    pub tokens: Vec<u32>,
    pub temperature: f64,
    pub avg_logprob: f64,
    pub compression_ratio: f64,
    pub no_speech_prob: f64,
}

/// OpenAI `verbose_json` envelope.
#[derive(Debug, Serialize)]
pub struct OpenAIVerboseResponse {
    pub task: &'static str,
    pub language: String,
    pub duration: f64,
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub segments: Option<Vec<OpenAISegment>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub words: Option<Vec<OpenAIWord>>,
}

fn openai_words(words: &[WordInfo]) -> Vec<OpenAIWord> {
    words
        .iter()
        .map(|w| OpenAIWord {
            word: w.word.clone(),
            start: w.start,
            end: w.end,
        })
        .collect()
}

fn openai_segments(words: &[WordInfo]) -> Vec<OpenAISegment> {
    to_transcript_segments(words)
        .into_iter()
        .enumerate()
        .map(|(i, seg)| {
            // Mean per-word confidence → fake avg_logprob in [-1, 0] so
            // clients that read the field get a plausible number. Purely
            // cosmetic; not a real log-probability.
            let avg_conf = if seg.words.is_empty() {
                0.0
            } else {
                seg.words.iter().map(|w| w.confidence as f64).sum::<f64>() / seg.words.len() as f64
            };
            OpenAISegment {
                id: i as u32,
                seek: (seg.start * 100.0).round() as u32,
                start: seg.start,
                end: seg.end,
                // OpenAI/Whisper often prefixes segment text with a space.
                text: format!(" {}", seg.text.trim()),
                tokens: Vec::new(),
                temperature: 0.0,
                avg_logprob: (avg_conf - 1.0).clamp(-1.0, 0.0),
                compression_ratio: 1.0,
                no_speech_prob: 0.0,
            }
        })
        .collect()
}

/// Build the OpenAI `verbose_json` value (pure, unit-testable).
pub fn build_verbose_response(
    result: &TranscribeResult,
    options: &OpenAITranscriptionOptions,
) -> OpenAIVerboseResponse {
    let language = options
        .language
        .as_deref()
        .map(normalize_language)
        .unwrap_or_else(|| "ru".into());
    OpenAIVerboseResponse {
        task: "transcribe",
        language,
        duration: result.duration_s,
        text: result.text.clone(),
        segments: options
            .include_segments
            .then(|| openai_segments(&result.words)),
        words: options.include_words.then(|| openai_words(&result.words)),
    }
}

/// Render a transcription result into an OpenAI-shaped HTTP response.
pub fn render_openai_response(
    result: &TranscribeResult,
    options: &OpenAITranscriptionOptions,
) -> Response {
    let opts = RenderOpts::default();
    let (chars, words) = (opts.max_chars_per_line, opts.max_words_per_line);
    let (content_type, body) = match options.response_format {
        OpenAIResponseFormat::Json => {
            return Json(OpenAIJsonResponse {
                text: result.text.clone(),
            })
            .into_response();
        }
        OpenAIResponseFormat::VerboseJson => {
            return Json(build_verbose_response(result, options)).into_response();
        }
        OpenAIResponseFormat::Text => ("text/plain; charset=utf-8", result.text.clone()),
        OpenAIResponseFormat::Srt => (
            "application/x-subrip; charset=utf-8",
            to_srt(&result.words, chars, words),
        ),
        OpenAIResponseFormat::Vtt => (
            "text/vtt; charset=utf-8",
            to_vtt(&result.words, chars, words),
        ),
    };
    (StatusCode::OK, [(header::CONTENT_TYPE, content_type)], body).into_response()
}
