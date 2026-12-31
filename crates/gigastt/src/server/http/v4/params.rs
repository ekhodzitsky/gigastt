//! Parse file requests and reject options incompatible with the loaded profile.

use super::{FileFamily, FileRunner};
use crate::server::{
    RuntimeLimits,
    http::{
        error::{ApiError, api_error},
        export::ExportParams,
    },
};
use axum::{
    body::Bytes,
    extract::Query,
    http::{StatusCode, Uri},
};
use gigastt_core::{export::ExportFormat, inference::v4::LanguageHint, model::TranscriptStyle};
use serde::Deserialize;
use std::collections::BTreeMap;

const SERVER_VAD: &str = "File VAD is configured on the server. Omit per-request VAD options.";

#[derive(Default, Deserialize)]
pub(super) struct FileSelectors {
    model_family: Option<String>,
    model_head: Option<String>,
    transcript_style: Option<String>,
    model_precision: Option<String>,
    language: Option<String>,
    language_hint: Option<String>,
    prompt: Option<String>,
}

#[derive(Default)]
pub(super) struct FileParams {
    pub(super) export: ExportParams,
    pub(super) selector: FileSelectors,
    pub(super) unknown: bool,
}

impl FileRunner {
    pub(super) fn file_options(&self, uri: &Uri) -> Result<(ExportParams, LanguageHint), ApiError> {
        let params = FileParams::parse(uri)?;
        let hint = validate_params(&params, self.style, self.family)?;
        Ok((params.export, hint))
    }
}

impl FileParams {
    pub(super) fn parse(uri: &Uri) -> Result<Self, ApiError> {
        let error = |_| {
            api_error(
                StatusCode::BAD_REQUEST,
                "Invalid v4 query options",
                "invalid_query",
            )
        };
        let Query(export) = Query::<ExportParams>::try_from_uri(uri).map_err(error)?;
        let Query(selector) = Query::<FileSelectors>::try_from_uri(uri).map_err(error)?;
        let Query(raw) = Query::<BTreeMap<String, String>>::try_from_uri(uri).map_err(error)?;
        Ok(Self {
            export,
            selector,
            unknown: raw.keys().any(|key| !known_key(key)),
        })
    }

    fn profile_conflict(&self, style: TranscriptStyle, family: FileFamily) -> bool {
        let requested = &self.selector;
        requested
            .model_family
            .as_deref()
            .is_some_and(|x| x != family.name())
            || requested
                .model_head
                .as_deref()
                .is_some_and(|x| x != family.head().as_str())
            || requested
                .transcript_style
                .as_deref()
                .is_some_and(|x| x != style.as_str())
            || requested
                .model_precision
                .as_deref()
                .is_some_and(|x| x != "fp32")
            || self
                .export
                .variant
                .as_deref()
                .is_some_and(|x| x != family.model_id(style))
    }

    fn unsupported_options(&self, family: FileFamily) -> bool {
        let export = &self.export;
        export.punctuation == Some(true)
            || export.itn == Some(true)
            || export.vad == Some(true)
            || export.diarization == Some(true)
            || export.hotwords.is_some()
            || export.hotwords_boost.is_some()
            || export.channels.as_deref().is_some_and(|x| x != "mono")
            || export.codec.is_some()
            || export.sample_rate.is_some()
            || self.selector.language.is_some()
            || (!matches!(family, FileFamily::MultilingualV2(_))
                && self.selector.language_hint.is_some())
            || self.selector.prompt.is_some()
            || self.unknown
    }
}

fn known_key(key: &str) -> bool {
    matches!(
        key,
        "model_family"
            | "model_head"
            | "transcript_style"
            | "model_precision"
            | "language"
            | "language_hint"
            | "prompt"
            | "format"
            | "download"
            | "max_chars_per_line"
            | "max_words_per_line"
            | "word_timestamps"
            | "segments"
            | "punctuation"
            | "itn"
            | "vad"
            | "hotwords"
            | "hotwords_boost"
            | "variant"
            | "channels"
            | "diarization"
            | "codec"
            | "sample_rate"
    )
}

pub(super) fn unsupported(message: &str) -> ApiError {
    api_error(StatusCode::BAD_REQUEST, message, "unsupported_v4_option")
}

pub(super) fn validate_params(
    params: &FileParams,
    style: TranscriptStyle,
    family: FileFamily,
) -> Result<LanguageHint, ApiError> {
    if params.profile_conflict(style, family) {
        return Err(api_error(
            StatusCode::CONFLICT,
            "Requested model profile is not loaded",
            "variant_not_loaded",
        ));
    }
    if matches!(family, FileFamily::V4Vad) && params.export.vad.is_some() {
        return Err(unsupported(SERVER_VAD));
    }
    if params.unsupported_options(family) {
        return Err(unsupported(
            "v4 requires full-context mono file input without extra normalization, unsupported request options, hotwords, diarization, VAD, split channels or headerless codecs",
        ));
    }
    if let Some(format) = &params.export.format {
        format.parse::<ExportFormat>().map_err(|_| {
            api_error(
                StatusCode::BAD_REQUEST,
                "Invalid export format",
                "invalid_format",
            )
        })?;
    }
    let Some(hint) = &params.selector.language_hint else {
        return Ok(family.default_hint());
    };
    hint.parse().map_err(|_| {
        api_error(
            StatusCode::BAD_REQUEST,
            "Invalid Multilingual-v2 language hint",
            "invalid_language_hint",
        )
    })
}

pub(super) fn validate_body(limits: &RuntimeLimits, body: &Bytes) -> Result<(), ApiError> {
    if body.is_empty() {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "Empty request body",
            "empty_body",
        ));
    }
    if body.len() > limits.body_limit_bytes {
        return Err(api_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "Request body exceeds configured size limit",
            "payload_too_large",
        ));
    }
    Ok(())
}

pub(super) fn validate_multilingual_openai_query(uri: &Uri) -> Result<(), ApiError> {
    validate_openai_query(
        uri,
        ["language", "language_hint"],
        "Invalid Multilingual-v2 OpenAI query options",
        "Multilingual-v2 OpenAI uses the server language hint; use /v1/transcribe for per-request hints",
    )
}

pub(super) fn validate_vad_openai_query(uri: &Uri) -> Result<(), ApiError> {
    validate_openai_query(
        uri,
        ["vad", "file_vad"],
        "Invalid v4 query options",
        SERVER_VAD,
    )
}

fn validate_openai_query(
    uri: &Uri,
    forbidden: [&str; 2],
    invalid: &str,
    message: &str,
) -> Result<(), ApiError> {
    let Query(pairs) = Query::<Vec<(String, String)>>::try_from_uri(uri)
        .map_err(|_| api_error(StatusCode::BAD_REQUEST, invalid, "invalid_query"))?;
    if pairs
        .iter()
        .any(|(key, _)| forbidden.contains(&key.as_str()))
    {
        return Err(unsupported(message));
    }
    Ok(())
}
