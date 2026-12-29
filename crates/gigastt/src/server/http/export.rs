//! Export query params and response rendering for `/v1/transcribe` and jobs.

use axum::http::StatusCode;
use axum::http::header;
use axum::response::Response;
use std::str::FromStr;

use gigastt_core::export::{ExportFormat, RenderOpts};

use super::error::{ApiError, api_error};

pub use super::super::file_input::ExportParams;

pub(super) fn export_format(params: &ExportParams) -> Result<ExportFormat, ApiError> {
    let name = params.format.as_deref().unwrap_or("json");
    if name.eq_ignore_ascii_case("json") {
        return Ok(ExportFormat::Json);
    }
    ExportFormat::from_str(name)
        .map_err(|e| api_error(StatusCode::BAD_REQUEST, &e.to_string(), "invalid_format"))
}

/// Render exports, returning `None` for the standard JSON response.
pub(super) fn render_export_response(
    result: &gigastt_core::inference::TranscribeResult,
    params: &ExportParams,
) -> Result<Option<Response>, ApiError> {
    let format = export_format(params)?;
    if format == ExportFormat::Json {
        return Ok(None);
    }

    let opts = RenderOpts {
        max_chars_per_line: params.max_chars_per_line.unwrap_or(80),
        max_words_per_line: params.max_words_per_line.unwrap_or(14),
        include_word_timestamps: params.word_timestamps.unwrap_or(false),
    };

    // Precedence for `format` × `segments`: only Markdown composes with
    // `segments=true`, switching to `### [mm:ss]` section headers over the same
    // cue boundaries as SRT/VTT. `txt`/`srt`/`vtt` ignore `segments` (flat /
    // already cue-based); plain `format=md` keeps the frontmatter + `# Transcript`
    // blob unchanged.
    let body = if format == ExportFormat::Md && params.segments.unwrap_or(false) {
        gigastt_core::export::to_md_segments(
            result,
            opts.max_chars_per_line,
            opts.max_words_per_line,
        )
    } else {
        format.render(result, &opts)
    };
    let mut builder = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, format.content_type());

    if let Some(filename) = &params.download {
        let filename = if filename.is_empty() {
            format!("transcript.{}", format.extension())
        } else {
            filename.clone()
        };
        // The filename is user-controlled (query param), so emit it as an
        // RFC 6266 value: quotes/semicolons can no longer inject extra header
        // parameters (filename spoofing) and non-ASCII names survive via
        // `filename*`. The helper output is pure ASCII, which makes the header
        // conversion infallible; keep the defensive fallback anyway.
        let disposition = header::HeaderValue::from_str(&content_disposition_attachment(&filename))
            .unwrap_or_else(|_| {
                header::HeaderValue::from_str(&format!(
                    "attachment; filename=\"transcript.{}\"",
                    format.extension()
                ))
                .expect("static content-disposition is always a valid header value")
            });
        builder = builder.header(header::CONTENT_DISPOSITION, disposition);
    }

    let response = builder.body(axum::body::Body::from(body)).map_err(|e| {
        api_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("failed to build response: {e}"),
            "internal_error",
        )
    })?;
    Ok(Some(response))
}

/// Build a `Content-Disposition: attachment` value for a user-controlled
/// filename per RFC 6266. The legacy quoted `filename=` parameter carries an
/// ASCII fallback (`"` / `\` / control / non-ASCII characters replaced by
/// `_`), and the full name travels percent-encoded in `filename*=UTF-8''…`
/// (RFC 5987 attr-char set emitted verbatim, everything else as `%XX` UTF-8
/// bytes). Without the fallback sanitization a name like `x"; filename*=…`
/// would splice extra parameters into the header — `HeaderValue` only rejects
/// control characters, not quotes or semicolons — letting an attacker spoof
/// the download filename seen by the client. The output is always printable
/// ASCII, so `HeaderValue::from_str` accepts it unconditionally.
pub(super) fn content_disposition_attachment(filename: &str) -> String {
    let mut fallback = String::with_capacity(filename.len());
    for c in filename.chars() {
        match c {
            '"' | '\\' => fallback.push('_'),
            c if c.is_ascii() && !c.is_ascii_control() => fallback.push(c),
            _ => fallback.push('_'),
        }
    }
    let mut encoded = String::with_capacity(filename.len());
    for &b in filename.as_bytes() {
        if b.is_ascii_alphanumeric() || b"!#$&+-.^_`|~".contains(&b) {
            encoded.push(char::from(b));
        } else {
            encoded.push_str(&format!("%{b:02X}"));
        }
    }
    format!("attachment; filename=\"{fallback}\"; filename*=UTF-8''{encoded}")
}
