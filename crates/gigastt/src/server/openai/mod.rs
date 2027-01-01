//! OpenAI Audio Transcriptions compatibility layer.
//!
//! Implements the subset of
//! [`POST /v1/audio/transcriptions`](https://platform.openai.com/docs/api-reference/audio/createTranscription)
//! that local agents (llama-swap, Hermes, OpenAI SDKs with a custom `base_url`)
//! actually exercise:
//!
//! | Form field | Behaviour |
//! |---|---|
//! | `file` | required audio bytes |
//! | `model` | accepted, ignored (single loaded head) |
//! | `response_format` | `json` (default) · `text` · `srt` · `vtt` · `verbose_json` |
//! | `language` | accepted; echoed in `verbose_json` (default `ru`) |
//! | `timestamp_granularities[]` | `word` / `segment` for `verbose_json` |
//! | `stream` | `true`/`false` — SSE of `transcript.text.delta` + `done` + `[DONE]` |
//! | `prompt`, `temperature` | accepted, ignored |
//!
//! Inference reuses the native pipeline; this module only shapes the request
//! and response envelopes. Streaming runs the real chunked encoder path and
//! maps progressive text to OpenAI transcript events (append-only deltas).

use axum::body::Bytes;
use axum::extract::Multipart;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Json, Response};

mod render;
pub use render::*;

/// Wire value of OpenAI `response_format`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OpenAIResponseFormat {
    /// `{"text":"..."}` — OpenAI default for whisper-1.
    #[default]
    Json,
    /// Raw transcript body (`text/plain`).
    Text,
    /// SubRip captions.
    Srt,
    /// WebVTT captions.
    Vtt,
    /// Whisper-style verbose JSON with optional segments/words.
    VerboseJson,
}

impl OpenAIResponseFormat {
    /// Parse an OpenAI `response_format` token. Unknown values are errors so
    /// clients get a typed 400 instead of a silent fallback.
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "json" => Ok(Self::Json),
            "text" => Ok(Self::Text),
            "srt" => Ok(Self::Srt),
            "vtt" => Ok(Self::Vtt),
            "verbose_json" => Ok(Self::VerboseJson),
            other => Err(format!(
                "Unsupported response_format '{other}'. Supported: json, text, srt, vtt, verbose_json"
            )),
        }
    }

    /// Wire token (for error messages).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Json => "json",
            Self::Text => "text",
            Self::Srt => "srt",
            Self::Vtt => "vtt",
            Self::VerboseJson => "verbose_json",
        }
    }
}

impl std::fmt::Display for OpenAIResponseFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Parsed OpenAI multipart options (everything except the audio file).
#[derive(Debug, Clone, Default)]
pub struct OpenAITranscriptionOptions {
    /// OpenAI `model` string — accepted for client compatibility, never used
    /// to select a head (single-engine server).
    pub model: Option<String>,
    /// OpenAI `language` (ISO-639-1 or longer names). Echoed in verbose JSON;
    /// does not reconfigure the loaded head.
    pub language: Option<String>,
    /// `response_format` (default `json`).
    pub response_format: OpenAIResponseFormat,
    /// Whether `verbose_json` should include word-level timestamps.
    pub include_words: bool,
    /// Whether `verbose_json` should include segment-level timestamps.
    pub include_segments: bool,
    /// When true, respond with an SSE stream of OpenAI transcript events
    /// instead of a single buffered body.
    pub stream: bool,
}

/// Fully parsed multipart request.
#[derive(Debug)]
pub struct OpenAITranscriptionRequest {
    pub file: Bytes,
    pub options: OpenAITranscriptionOptions,
}

fn bad_request(msg: &str, code: &str) -> Box<Response> {
    let body = Json(serde_json::json!({"error": msg, "code": code}));
    Box::new((StatusCode::BAD_REQUEST, body).into_response())
}

fn malformed(error: axum::extract::multipart::MultipartError) -> Box<Response> {
    tracing::error!("OpenAI multipart parse failed: {error:#}");
    bad_request("Invalid multipart body", "invalid_multipart")
}

/// Normalize a client-supplied language tag for echo in `verbose_json`.
///
/// Accepts ISO-639-1 (`ru`, `en`) and a few common full names. Unknown tokens
/// are lowercased and passed through unchanged so multi-lingual heads keep
/// whatever the client sent.
pub fn normalize_language(raw: &str) -> String {
    let t = raw.trim();
    if t.is_empty() {
        return "ru".into();
    }
    match t.to_ascii_lowercase().as_str() {
        "ru" | "rus" | "russian" | "ru-ru" => "ru".into(),
        "en" | "eng" | "english" | "en-us" | "en-gb" => "en".into(),
        "kk" | "kaz" | "kazakh" => "kk".into(),
        "ky" | "kir" | "kyrgyz" => "ky".into(),
        "uz" | "uzb" | "uzbek" => "uz".into(),
        other => other.to_string(),
    }
}

/// Apply one form field into `options`. Returns `Err(message)` for invalid
/// `response_format` / granularities. Pure: unit-testable without Multipart.
pub fn apply_openai_form_field(
    options: &mut OpenAITranscriptionOptions,
    name: &str,
    value: &[u8],
) -> Result<(), String> {
    let text = || String::from_utf8_lossy(value);
    match name {
        "model" if !value.is_empty() => options.model = Some(text().into_owned()),
        "language" if !value.is_empty() => options.language = Some(text().into_owned()),
        "response_format" => {
            options.response_format = OpenAIResponseFormat::parse(&text())?;
        }
        // OpenAI SDKs send either `timestamp_granularities[]` or bare
        // `timestamp_granularities` as repeated fields.
        "timestamp_granularities[]" | "timestamp_granularities" => {
            match text().trim().to_ascii_lowercase().as_str() {
                "word" => options.include_words = true,
                "segment" => options.include_segments = true,
                "" => {}
                other => {
                    return Err(format!(
                        "Unsupported timestamp_granularity '{other}'. Supported: word, segment"
                    ));
                }
            }
        }
        "stream" => {
            let raw = text();
            options.stream = parse_bool_form(&raw).ok_or_else(|| {
                format!("Invalid stream value '{}'. Use true or false", raw.trim())
            })?;
        }
        // Ignore prompt, temperature and other SDK fields.
        _ => {}
    }
    Ok(())
}

/// Parse OpenAI-style form booleans (`true`/`false`/`1`/`0`).
fn parse_bool_form(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Some(true),
        "false" | "0" | "no" | "off" | "" => Some(false),
        _ => None,
    }
}

/// After all fields are applied, resolve default granularities for
/// `verbose_json`: if the client requested neither, include segments only
/// (OpenAI historical default). Streaming is incompatible with caption
/// `response_format`s (SSE is always text-delta events).
pub fn finalize_openai_options(options: &mut OpenAITranscriptionOptions) -> Result<(), String> {
    if options.response_format == OpenAIResponseFormat::VerboseJson
        && !options.include_words
        && !options.include_segments
    {
        options.include_segments = true;
    }
    if options.stream {
        match options.response_format {
            OpenAIResponseFormat::Json | OpenAIResponseFormat::Text => {}
            other => {
                return Err(format!(
                    "stream=true is not supported with response_format='{other}'. Use json or text (or omit response_format)"
                ));
            }
        }
    }
    Ok(())
}

mod sse;
pub use sse::{OpenAIStreamAssembler, sse_delta_payload, sse_done_payload, sse_event_data};

/// Only admitted callers supply the transport's upper bound, including headers.
pub async fn parse_openai_multipart(
    multipart: Multipart,
    upper: Option<u64>,
) -> Result<OpenAITranscriptionRequest, Box<Response>> {
    parse_openai_multipart_mode(multipart, false, upper).await
}

#[cfg(v4_inference)]
pub(crate) async fn parse_v4_openai_multipart(
    multipart: Multipart,
) -> Result<OpenAITranscriptionRequest, Box<Response>> {
    parse_openai_multipart_mode(multipart, true, None).await
}

async fn parse_openai_multipart_mode(
    mut multipart: Multipart,
    strict_v4: bool,
    upper: Option<u64>,
) -> Result<OpenAITranscriptionRequest, Box<Response>> {
    let mut file = None;
    let mut options = OpenAITranscriptionOptions::default();
    let mut seen = std::collections::BTreeSet::new();
    while let Some(field) = multipart.next_field().await.map_err(malformed)? {
        let name = field.name().unwrap_or_default().to_owned();
        if strict_v4 && !seen.insert(name.clone()) {
            return Err(bad_request(
                "Duplicate v4 multipart field",
                "invalid_multipart",
            ));
        }
        let data = field.bytes().await.map_err(malformed)?;
        if name == "file" {
            file = Some(data);
        } else if let Err(error) = apply_option(&mut options, &name, &data, strict_v4) {
            // Count the whole body: next_field can read ahead past headers.
            if upper.is_some_and(|bytes| bytes <= 4 * 1024 * 1024) {
                discard_tail(&mut multipart).await;
            }
            return Err(error);
        }
    }
    finalize_openai_options(&mut options)
        .map_err(|msg| bad_request(&msg, "invalid_stream_options"))?;
    let file =
        file.ok_or_else(|| bad_request("Missing required form field: file", "missing_file"))?;
    if file.is_empty() {
        return Err(bad_request("Empty request body", "empty_body"));
    }
    Ok(OpenAITranscriptionRequest { file, options })
}

fn apply_option(
    options: &mut OpenAITranscriptionOptions,
    name: &str,
    data: &[u8],
    strict_v4: bool,
) -> Result<(), Box<Response>> {
    use super::router::{is_v4_model_id, is_v4_selector};
    if !strict_v4
        && (is_v4_selector(name)
            || (name == "model" && std::str::from_utf8(data).is_ok_and(is_v4_model_id)))
    {
        let body = Json(serde_json::json!({
            "error": "Explicit v4 model selection requires a v4 file server",
            "code": "variant_not_loaded",
        }));
        return Err(Box::new((StatusCode::CONFLICT, body).into_response()));
    }
    let code = match name {
        "response_format" => "invalid_response_format",
        "timestamp_granularities[]" | "timestamp_granularities" => "invalid_timestamp_granularity",
        "stream" => "invalid_stream",
        _ if strict_v4 && name != "model" => {
            return Err(bad_request(
                "Unsupported v4 OpenAI option; language hints, prompts and sampling options are unavailable",
                "unsupported_v4_option",
            ));
        }
        _ => "invalid_multipart",
    };
    apply_openai_form_field(options, name, data).map_err(|msg| bad_request(&msg, code))
}

// An unread upload can reset the connection before the client sees the rejection.
async fn discard_tail(multipart: &mut Multipart) {
    use tokio::time::{Duration, Instant, timeout_at};
    let deadline = Instant::now() + Duration::from_millis(200);
    let drain = async {
        for _ in 0..8 {
            if Instant::now() >= deadline {
                return;
            }
            let Ok(Some(mut field)) = multipart.next_field().await else {
                return;
            };
            while Instant::now() < deadline {
                match field.chunk().await {
                    Ok(Some(_)) => {}
                    Ok(None) => break,
                    Err(_) => return,
                }
            }
        }
    };
    timeout_at(deadline, drain).await.unwrap_or_default();
}

#[cfg(test)]
mod tests;
