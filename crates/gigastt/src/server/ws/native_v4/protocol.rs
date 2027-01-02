//! URL selection and validation of commands against the negotiated profile.
use super::Problem;
use axum::{extract::Query, http::Uri};
use gigastt_core::{
    inference::v4::LanguageHint,
    model::{PackHead, TranscriptStyle, V4StreamContext},
    protocol::native_v4 as wire,
};
use serde::Deserialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Selection {
    pub(super) context: V4StreamContext,
    pub(super) style: TranscriptStyle,
    pub(super) hint: Option<LanguageHint>,
    pub(super) head: PackHead,
}

pub(super) fn family(hint: Option<LanguageHint>) -> &'static str {
    match hint {
        Some(_) => "gigaam_multilingual_v2",
        None => "gigaam_v4",
    }
}

impl Selection {
    pub(super) fn family(self) -> &'static str {
        family(self.hint)
    }
    pub(super) fn protocol_version(self) -> &'static str {
        match self.hint {
            Some(_) => wire::MULTILINGUAL_PROTOCOL_VERSION,
            None => wire::PROTOCOL_VERSION,
        }
    }
    fn language(self, value: &str, code: &'static str) -> Result<LanguageHint, Problem> {
        if self.hint.is_none() {
            let message = "Language hint requires Multilingual-v2 streaming";
            return Err(Problem::new(code, message));
        }
        let message = "Invalid Multilingual-v2 language hint";
        value
            .parse()
            .map_err(|_| Problem::new("invalid_language_hint", message))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Selectors {
    future_context_ms: Option<u16>,
    transcript_style: Option<String>,
    model_family: Option<String>,
    model_head: Option<String>,
    model_precision: Option<String>,
    language_hint: Option<String>,
}

pub(super) fn parse_selection(uri: &Uri, mut default: Selection) -> Result<Selection, Problem> {
    let Query(q) = Query::<Selectors>::try_from_uri(uri)
        .map_err(|_| Problem::new("invalid_query", "Invalid native v4 WebSocket query"))?;
    if q.model_family.is_some_and(|x| x != default.family())
        || q.model_head.is_some_and(|x| x != default.head.as_str())
        || q.model_precision.is_some_and(|x| x != "fp32")
    {
        let message = "Native streaming model selection must match the loaded FP32 family and head";
        return Err(Problem::new("unsupported_model", message));
    }
    if let Some(ms) = q.future_context_ms {
        let message = "Native v4 future context must be 160, 320, or 640 ms";
        default.context = V4StreamContext::from_millis(ms)
            .map_err(|_| Problem::new("invalid_future_context", message))?;
    }
    if let Some(style) = q.transcript_style {
        let message = "Native v4 transcript style must be raw or e2e";
        default.style = style
            .parse()
            .map_err(|_| Problem::new("invalid_transcript_style", message))?;
    }
    if let Some(hint) = q.language_hint {
        default.hint = Some(default.language(&hint, "invalid_query")?);
    }
    Ok(default)
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum Control {
    Stop,
    Configure(Configure),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Configure {
    sample_rate: Option<u32>,
    protocol_version: Option<String>,
    diarization: Option<bool>,
    punctuation: Option<bool>,
    itn: Option<bool>,
    endpoint_mode: Option<String>,
    future_context_ms: Option<u16>,
    transcript_style: Option<String>,
    language_hint: Option<String>,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Command {
    Configure,
    Stop,
}

pub(super) fn command(text: &str, selection: Selection, started: bool) -> Result<Command, Problem> {
    let message = "Unsupported native v4 WebSocket command or option";
    let decoded = serde_json::from_str::<Control>(text)
        .map_err(|_| Problem::new("invalid_configure", message))?;
    let Control::Configure(c) = decoded else {
        return Ok(Command::Stop);
    };
    if started {
        let message = "Configure must precede the first audio frame";
        return Err(Problem::new("configure_too_late", message));
    }
    if c.sample_rate.is_some_and(|rate| rate != 16000) {
        let message = "Native v4 streaming requires 16 kHz mono PCM16";
        return Err(Problem::new("invalid_sample_rate", message));
    }
    if c.protocol_version.as_deref().is_some_and(|v| {
        !matches!(v, "1.0" | "1.1" | "1.2" | "1.3" | wire::PROTOCOL_VERSION)
            && v != selection.protocol_version()
    }) {
        let message = if selection.hint.is_some() {
            "Multilingual-v2 streaming accepts protocol 1.0 through 1.5"
        } else {
            "Native v4 streaming accepts protocol 1.0 through 1.4"
        };
        return Err(Problem::new("unsupported_protocol_version", message));
    }
    c.validate_options(selection)?;
    Ok(Command::Configure)
}

impl Configure {
    fn validate_options(self, selection: Selection) -> Result<(), Problem> {
        if [self.diarization, self.punctuation, self.itn].contains(&Some(true))
            || self.endpoint_mode.is_some_and(|m| m != "manual")
        {
            let message = "Native v4 streaming supports only manual Stop and no postprocessing";
            return Err(Problem::new("unsupported_option", message));
        }
        let context = selection.context.future_context_ms();
        let style = selection.style.as_str();
        if self.future_context_ms.is_some_and(|v| v != context)
            || self.transcript_style.is_some_and(|v| v != style)
        {
            let message =
                "Select native v4 style and context in the WebSocket URL; reconnect to change them";
            return Err(Problem::new("configuration_locked", message));
        }
        if let Some(hint) = self.language_hint {
            let requested = selection.language(&hint, "invalid_configure")?;
            if selection.hint.map(LanguageHint::as_vector) != Some(requested.as_vector()) {
                let message = "Select language hint in the WebSocket URL; reconnect to change it";
                return Err(Problem::new("configuration_locked", message));
            }
        }
        Ok(())
    }
}
