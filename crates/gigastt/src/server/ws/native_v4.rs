//! Explicit native cached v4 WebSocket implementation, separate from v3.
use axum::{
    Json,
    extract::ws::{WebSocket, WebSocketUpgrade},
    http::{HeaderMap, StatusCode, Uri},
    response::{IntoResponse, Response},
};
use gigastt_core::{
    error::GigasttError,
    inference::v4::{
        LanguageHint, MultilingualV2StreamingEngine, MultilingualV2StreamingSession,
        V4_STREAM_MAX_PACKET_SAMPLES, V4_STREAM_MAX_SESSIONS, V4StreamingEngine, V4StreamingPacket,
        V4StreamingSession,
    },
    model::{PackHead, TranscriptStyle, V4_STREAMING_CONTEXTS_MS, V4StreamContext},
    protocol::native_v4 as wire,
};
use serde_json::json;
use std::sync::{Arc, atomic::AtomicBool};
use tokio::sync::Semaphore;
use tokio_util::{sync::CancellationToken, task::TaskTracker};
use tracing::Instrument;

use super::native_protocol_requested;
use crate::server::{
    RuntimeLimits,
    metrics::{MetricsRegistry, WsMetricsGuard},
};
use protocol::{Selection, parse_selection};

mod model_loading;
mod protocol;
mod publication;
mod session;
#[cfg(test)]
mod tests;
mod transport;
#[cfg(test)]
pub(crate) use tests::NativeTestMode;
#[cfg(test)]
use tests::TestNativeSession;

#[derive(Debug, Clone, Copy)]
struct Problem {
    code: &'static str,
    message: &'static str,
}
impl Problem {
    const fn new(code: &'static str, message: &'static str) -> Self {
        Self { code, message }
    }
    fn reject(self, status: StatusCode) -> Response {
        (
            status,
            Json(json!({"error": self.message, "code": self.code})),
        )
            .into_response()
    }
}

/// Explicit side-loaded native streaming model for a v4 file server.
pub struct NativeV4Streaming {
    engine: NativeEngine,
    default_context: V4StreamContext,
    default_hint: Option<LanguageHint>,
}
enum NativeEngine {
    V4(Arc<V4StreamingEngine>),
    Multilingual(MultilingualV2StreamingEngine),
    #[cfg(test)]
    Mock(NativeTestMode),
}
enum NativeSession {
    V4(V4StreamingSession),
    Multilingual(MultilingualV2StreamingSession),
    #[cfg(test)]
    Mock(TestNativeSession),
}

impl NativeSession {
    fn evidence_confidence(&self, style: TranscriptStyle) -> Option<f32> {
        match self {
            Self::Multilingual(session) if style == TranscriptStyle::Raw => {
                session.raw_evidence_confidence()
            }
            _ => None,
        }
    }

    fn push_pcm(
        &mut self,
        pcm: &[f32],
        final_packet: bool,
        cancel: Option<&AtomicBool>,
    ) -> Result<V4StreamingPacket, GigasttError> {
        match self {
            Self::V4(s) => s.push_pcm(pcm, final_packet, cancel),
            Self::Multilingual(s) => s.push_pcm(pcm, final_packet, cancel),
            #[cfg(test)]
            Self::Mock(s) => s.push_pcm(pcm, final_packet),
        }
    }
}
impl NativeEngine {
    fn head(&self) -> PackHead {
        match self {
            Self::V4(e) => e.head(),
            Self::Multilingual(_) => PackHead::Rnnt,
            #[cfg(test)]
            Self::Mock(_) => PackHead::Rnnt,
        }
    }
    fn start(&self, s: Selection) -> Result<NativeSession, GigasttError> {
        if self.head() != s.head {
            return Err(GigasttError::InvalidInput {
                message: "native streaming head mismatch".into(),
            });
        }
        match (self, s.hint) {
            (Self::V4(e), None) => e
                .start_session(s.context, s.style.into())
                .map(NativeSession::V4),
            (Self::Multilingual(e), Some(h)) => e
                .start_session(s.context, s.style.into(), h)
                .map(NativeSession::Multilingual),
            #[cfg(test)]
            (Self::Mock(mode), None) => mode.start(s.style).map(NativeSession::Mock),
            _ => Err(GigasttError::InvalidInput {
                message: "native streaming family mismatch".into(),
            }),
        }
    }
}

pub(crate) struct NativeRuntime {
    pub limits: Arc<RuntimeLimits>,
    pub shutdown: CancellationToken,
    pub tracker: TaskTracker,
    pub metrics_registry: Option<Arc<MetricsRegistry>>,
}
pub(crate) struct NativeState {
    engine: NativeEngine,
    default: Selection,
    slots: Arc<Semaphore>,
    runtime: NativeRuntime,
}
impl NativeState {
    pub(crate) fn new(
        stream: NativeV4Streaming,
        style: TranscriptStyle,
        runtime: NativeRuntime,
    ) -> Self {
        let head = stream.head();
        Self {
            engine: stream.engine,
            default: Selection {
                context: stream.default_context,
                style,
                hint: stream.default_hint,
                head,
            },
            slots: Arc::new(Semaphore::new(V4_STREAM_MAX_SESSIONS)),
            runtime,
        }
    }
    fn max_bytes(&self) -> usize {
        self.runtime
            .limits
            .ws_frame_max_bytes
            .min(V4_STREAM_MAX_PACKET_SAMPLES * 2)
    }
    pub(crate) fn capability(&self) -> serde_json::Value {
        self.capability_for(self.default)
    }
    fn capability_for(&self, selection: Selection) -> serde_json::Value {
        let mut value = json!(wire::ReadyCapability {
            model_family: selection.family(),
            model_head: selection.head.as_str(),
            model_precision: "fp32",
            transcript_style: selection.style.as_str(),
            future_context_ms: selection.context.future_context_ms(),
            supported_future_context_ms: V4_STREAMING_CONTEXTS_MS,
            max_packet_bytes: self.max_bytes(),
            endpoint_mode: "manual",
        });
        if let Some(hint) = selection.hint {
            value["language_conditioning"] = json!({"vector":hint.as_vector(),"supported_tags":LanguageHint::TAGS,"alias_kz":"kk","detected_language":false});
        }
        value
    }
    pub(crate) fn upgrade(
        self: Arc<Self>,
        ws: WebSocketUpgrade,
        uri: Uri,
        headers: &HeaderMap,
    ) -> Response {
        if self.runtime.shutdown.is_cancelled() {
            return Problem::new("shutting_down", "Server shutting down")
                .reject(StatusCode::SERVICE_UNAVAILABLE);
        }
        if !native_protocol_requested(headers) {
            return Problem::new(
                "native_protocol_required",
                "Select the gigastt-native-v4 WebSocket subprotocol explicitly",
            )
            .reject(StatusCode::BAD_REQUEST);
        }
        let selection = match parse_selection(&uri, self.default) {
            Ok(selection) => selection,
            Err(e) => return e.reject(StatusCode::BAD_REQUEST),
        };
        let request_id = super::request_id(headers);
        let cap = self.max_bytes();
        ws.protocols([wire::SUBPROTOCOL])
            .max_message_size(cap)
            .max_frame_size(cap)
            .on_upgrade(move |socket| {
                let span = tracing::info_span!("native_v4_ws",request_id=%request_id);
                async move {
                    let tracker = self.runtime.tracker.clone();
                    tracker.track_future(self.handle(socket, selection)).await
                }
                .instrument(span)
            })
    }
    async fn handle(self: Arc<Self>, socket: WebSocket, selection: Selection) {
        let _ws_guard = WsMetricsGuard::new(self.runtime.metrics_registry.clone());
        if let Err(error) = self.run(socket, selection).await {
            tracing::debug!(%error,"Native v4 WebSocket closed");
        }
    }
}
