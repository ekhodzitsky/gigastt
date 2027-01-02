//! Validate a Configure command before applying its ordered, per-field overrides.
use super::*;
use crate::server::config::SUPPORTED_RATES;
use gigastt_core::inference::{CommitPolicy, EndpointMode, EndpointSilence};
use gigastt_core::protocol::{MIN_PROTOCOL_VERSION, PROTOCOL_VERSION};

impl Session<'_> {
    pub(in crate::server::ws) async fn configure(
        &mut self,
        sink: &mut WsSink,
        message: ClientMessage,
    ) -> Result<FrameOutcome> {
        let ClientMessage::Configure {
            sample_rate,
            #[cfg(feature = "diarization-runtime")]
            diarization,
            protocol_version,
            endpoint_silence_ms,
            commit_policy,
            ..
        } = &message
        else {
            return Ok(FrameOutcome::Continue);
        };
        let options = match validate_configure(
            self.input.started,
            protocol_version.as_deref(),
            *endpoint_silence_ms,
            commit_policy.as_deref(),
        ) {
            Ok(options) => options,
            Err(error) => return error.send(sink).await,
        };
        self.configure_rate(sink, *sample_rate).await?;
        #[cfg(feature = "diarization-runtime")]
        if let Some(enable) = *diarization
            && let Err(reason) = self.configure_speakers(enable).await?
        {
            return send_abort(sink, &self.control, reason).await;
        }
        match self.apply_overrides(message, options) {
            Ok(()) => Ok(FrameOutcome::Continue),
            Err(error) => error.send(sink).await,
        }
    }

    // A bad rate is local to the field. Other settings still apply.
    async fn configure_rate(&mut self, sink: &mut WsSink, rate: Option<u32>) -> Result<()> {
        if let Some(rate) = rate {
            if SUPPORTED_RATES.contains(&rate) {
                self.input.rate = Some(rate);
                tracing::info!(target: LOG_TARGET, "Client {} configured sample rate: {rate}Hz", self.peer);
            } else {
                ConfigureError::Rate(rate).send(sink).await?;
            }
        }
        Ok(())
    }

    fn apply_overrides(
        &mut self,
        message: ClientMessage,
        (silence, policy): (Option<EndpointSilence>, Option<CommitPolicy>),
    ) -> Result<(), ConfigureError> {
        let ClientMessage::Configure {
            punctuation,
            itn,
            endpoint_mode,
            min_silence_ms,
            ..
        } = message
        else {
            return Ok(());
        };
        let Some(Decoder { state, .. }) = self.decoder.as_mut() else {
            return Ok(());
        };
        let peer = self.peer;
        state.endpoint_silence = silence.unwrap_or(state.endpoint_silence);
        state.commit_policy = policy.unwrap_or(state.commit_policy);
        if let Some(p) = punctuation {
            tracing::info!(target: LOG_TARGET, "Client {peer} configured punctuation: {p}");
            state.punctuation = Some(p);
        }
        if let Some(i) = itn {
            tracing::info!(target: LOG_TARGET, "Client {peer} configured itn: {i}");
            state.itn = Some(i);
        }
        // A bad mode keeps earlier overrides and skips the VAD update.
        if let Some(token) = endpoint_mode {
            let mode = EndpointMode::parse_token(&token).ok_or(ConfigureError::Mode(token))?;
            tracing::info!(target: LOG_TARGET, %peer, ?mode, "Configured endpoint mode");
            state.endpoint_mode = mode;
        }
        if let Some(ms) = min_silence_ms {
            Self::configure_vad(&self.engine, peer, state, ms);
        }
        Ok(())
    }

    fn configure_vad(engine: &Engine, peer: SocketAddr, state: &mut StreamingState, ms: u32) {
        if !engine.has_vad() {
            tracing::debug!(target: LOG_TARGET, %peer, ms, "Ignoring min_silence_ms without VAD");
        } else {
            let mut cfg = *engine.vad_config();
            cfg.min_silence_ms = ms;
            state.vad_endpointer = Some(gigastt_core::vad::VadEndpointer::new(&cfg));
            tracing::info!(target: LOG_TARGET, "Client {peer} configured min_silence_ms: {ms}");
        }
    }

    #[cfg(feature = "diarization-runtime")]
    async fn configure_speakers(&mut self, enable: bool) -> Result<Result<(), StreamAbort>> {
        tracing::info!(target: LOG_TARGET, "Client {} configured diarization: {enable}", self.peer);
        let engine = self.engine.clone();
        let loaded =
            initialize_stream_state(move || engine.create_state(enable), &self.control).await;
        let mut fresh = match loaded {
            Ok(joined) => joined?,
            Err(reason) => return Ok(Err(reason)),
        };
        if let Some(work) = self.decoder.as_mut() {
            recovery::reconfigure_before_audio(&mut work.state, &mut fresh);
            work.state = fresh;
        }
        Ok(Ok(()))
    }
}

#[cfg(feature = "diarization-runtime")]
pub(super) async fn initialize_stream_state<T: Send + 'static>(
    create: impl FnOnce() -> T + Send + 'static,
    control: &StreamControl<'_>,
) -> Result<Result<T, tokio::task::JoinError>, StreamAbort> {
    await_decode(spawn_worker(create), control).await
}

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
            Self::TooLate => frame_error(
                "configure_too_late",
                "Configure must be sent before first audio frame",
            ),
            Self::Protocol(ver) => frame_error(
                "unsupported_protocol_version",
                format!(
                    "Unsupported protocol version: {ver}. Supported: {MIN_PROTOCOL_VERSION} through {PROTOCOL_VERSION}"
                ),
            ),
            Self::Silence(message) => frame_error("invalid_endpoint_silence_ms", message),
            Self::Commit => frame_error(
                "invalid_commit_policy",
                "Unsupported commit_policy. Supported: auto, on_finalize, stable_prefix",
            ),
            Self::Rate(hz) => frame_error(
                "invalid_sample_rate",
                format!("Unsupported sample rate: {hz}Hz. Supported: {SUPPORTED_RATES:?}"),
            ),
            Self::Mode(mode) => frame_error(
                "invalid_endpoint_mode",
                format!("Unsupported endpoint_mode: {mode}. Supported: auto, assistant, manual"),
            ),
        }
    }

    async fn send(self, sink: &mut WsSink) -> Result<FrameOutcome> {
        use FrameOutcome::{Break, Continue};
        let fatal = matches!(self, Self::Protocol(_));
        send_server_message(sink, &self.into_message()).await?;
        Ok(if fatal { Break } else { Continue })
    }
}

pub(super) fn validate_configure(
    started: bool,
    version: Option<&str>,
    silence_ms: Option<u32>,
    policy: Option<&str>,
) -> Result<(Option<EndpointSilence>, Option<CommitPolicy>), ConfigureError> {
    if started {
        return Err(ConfigureError::TooLate);
    }
    if let Some(ver) = version
        && ![MIN_PROTOCOL_VERSION, "1.1", "1.2", PROTOCOL_VERSION].contains(&ver)
    {
        return Err(ConfigureError::Protocol(ver.into()));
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
        Some("sample_rate") => frame_error("invalid_sample_rate", message),
        _ => frame_error("invalid_configure", message),
    })
}
