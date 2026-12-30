use super::{FrameOutcome, SUPPORTED_RATES, WsSink, send_server_message};
use anyhow::Result;
use gigastt_core::inference::{CommitPolicy, EndpointSilence};
use gigastt_core::protocol::{MIN_PROTOCOL_VERSION, PROTOCOL_VERSION, ServerMessage};

#[derive(Debug)]
pub(super) enum ConfigureError {
    TooLate,
    Protocol(String),
    Silence(String),
    Commit,
    Rate(u32),
    Mode(String),
}

impl ConfigureError {
    fn into_message(self) -> ServerMessage {
        match self {
            Self::TooLate => ServerMessage::Error {
                code: "configure_too_late".into(),
                message: "Configure must be sent before first audio frame".into(),
                retry_after_ms: None,
            },
            Self::Protocol(ver) => ServerMessage::Error {
                code: "unsupported_protocol_version".into(),
                message: format!(
                    "Unsupported protocol version: {ver}. Supported: {MIN_PROTOCOL_VERSION} through {PROTOCOL_VERSION}"
                ),
                retry_after_ms: None,
            },
            Self::Silence(message) => ServerMessage::Error {
                code: "invalid_endpoint_silence_ms".into(),
                message,
                retry_after_ms: None,
            },
            Self::Commit => ServerMessage::Error {
                code: "invalid_commit_policy".into(),
                message: "Unsupported commit_policy. Supported: auto, on_finalize, stable_prefix"
                    .into(),
                retry_after_ms: None,
            },
            Self::Rate(hz) => ServerMessage::Error {
                code: "invalid_sample_rate".into(),
                message: format!("Unsupported sample rate: {hz}Hz. Supported: {SUPPORTED_RATES:?}"),
                retry_after_ms: None,
            },
            Self::Mode(mode) => ServerMessage::Error {
                code: "invalid_endpoint_mode".into(),
                message: format!(
                    "Unsupported endpoint_mode: {mode}. Supported: auto, assistant, manual"
                ),
                retry_after_ms: None,
            },
        }
    }

    pub(super) async fn send(self, sink: &mut WsSink) -> Result<FrameOutcome> {
        use FrameOutcome::{Break, Continue};
        let fatal = matches!(self, Self::Protocol(_));
        send_server_message(sink, &self.into_message()).await?;
        Ok(if fatal { Break } else { Continue })
    }
}

pub(super) fn validate_configure(
    started: bool,
    version: Option<String>,
    silence_ms: Option<u32>,
    policy: Option<&str>,
) -> Result<(Option<EndpointSilence>, Option<CommitPolicy>), ConfigureError> {
    if started {
        return Err(ConfigureError::TooLate);
    }
    if let Some(ver) = version
        && ![MIN_PROTOCOL_VERSION, "1.1", "1.2", PROTOCOL_VERSION].contains(&ver.as_str())
    {
        return Err(ConfigureError::Protocol(ver));
    }
    let silence = silence_ms
        .map(EndpointSilence::new)
        .transpose()
        .map_err(|error| ConfigureError::Silence(error.to_string()))?;
    let policy = policy
        .map(|token| CommitPolicy::parse_token(token).ok_or(ConfigureError::Commit))
        .transpose()?;
    Ok((silence, policy))
}

/// Only inspect JSON after typed deserialization failed. Never echo submitted values.
pub(in crate::server::ws) fn malformed_configure(text: &str) -> Option<ServerMessage> {
    let msg: serde_json::Value = serde_json::from_str(text).ok()?;
    if msg.get("type")? != "configure" {
        return None;
    }
    let field = msg.as_object()?.iter().find_map(|(key, value)| {
        let valid = match key.as_str() {
            "sample_rate" | "endpoint_silence_ms" | "min_silence_ms" => {
                value.as_u64().is_some_and(|n| u32::try_from(n).is_ok())
            }
            "protocol_version" | "endpoint_mode" | "commit_policy" => value.is_string(),
            "punctuation" | "itn" | "diarization" => value.is_boolean(),
            _ => return None,
        };
        (!valid && !value.is_null()).then_some(key.as_str())
    });
    let message = format!("Invalid value for {}", field.unwrap_or("configure"));
    Some(match field {
        Some("endpoint_silence_ms") => ConfigureError::Silence(message).into_message(),
        Some("sample_rate") => ServerMessage::Error {
            code: "invalid_sample_rate".into(),
            message,
            retry_after_ms: None,
        },
        _ => ServerMessage::Error {
            code: "invalid_configure".into(),
            message,
            retry_after_ms: None,
        },
    })
}
