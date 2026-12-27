//! Full-context file profiles and their public server entry points.
use super::state::JobServerState;
use crate::server::{
    RuntimeLimits, ServerConfig,
    jobs::InMemoryJobStore,
    ws::native_v4::{NativeState, NativeV4Streaming},
};
use axum::body::Bytes;
use gigastt_core::{
    error::GigasttError,
    inference::{
        TranscribeResult,
        v4::{
            GIGAAM_VAD_MAX_INPUT_SECONDS, GigaamVad, LanguageHint, MultilingualV2Engine,
            V4CtcEngine, V4CtcTranscription, V4Engine, V4Transcription,
        },
    },
    model::{PackHead, TranscriptStyle, ctc_classes},
};
use std::sync::{Arc, atomic::AtomicBool};
use tokio::sync::Semaphore;
use tokio_util::{sync::CancellationToken, task::TaskTracker};

mod handlers;
mod jobs;
mod params;
mod router;
mod runner;
mod service;

use params::{
    FileParams, unsupported, validate_body, validate_multilingual_openai_query, validate_params,
    validate_vad_openai_query,
};
use runner::{RunError, api_run_error};

#[cfg(test)]
#[path = "v4/tests/native_metrics.rs"]
mod native_metrics_tests;
#[cfg(test)]
mod tests;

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

type NativeRun = Arc<
    dyn Fn(Bytes, Option<f64>, LanguageHint, &AtomicBool) -> Result<TranscribeResult, GigasttError>
        + Send
        + Sync,
>;
#[derive(Clone)]
struct FileRunner {
    decode: Option<NativeRun>,
    style: TranscriptStyle,
    family: FileFamily,
    job_store: Option<Arc<InMemoryJobStore>>,
    slot: Arc<Semaphore>,
    limits: Arc<RuntimeLimits>,
    shutdown: CancellationToken,
    tracker: TaskTracker,
}
struct FileState {
    runner: FileRunner,
    jobs: Option<JobServerState>,
    native_ws: Option<Arc<NativeState>>,
}

#[derive(Debug, Clone, Copy)]
enum FileFamily {
    V4,
    V4Vad,
    V4Ctc,
    MultilingualV2(LanguageHint),
}

impl FileFamily {
    const fn name(self) -> &'static str {
        match self {
            Self::V4 | Self::V4Vad | Self::V4Ctc => "gigaam_v4",
            Self::MultilingualV2(_) => "gigaam_multilingual_v2",
        }
    }

    const fn head(self) -> PackHead {
        match self {
            Self::V4Ctc => PackHead::Ctc,
            _ => PackHead::Rnnt,
        }
    }

    const fn display_name(self) -> &'static str {
        match self {
            Self::V4 | Self::V4Vad => "GigaAM v4 RNNT FP32",
            Self::V4Ctc => "GigaAM v4 CTC FP32",
            Self::MultilingualV2(_) => "GigaAM Multilingual-v2 RNNT FP32",
        }
    }

    const fn vocab_size(self, style: TranscriptStyle) -> usize {
        match self {
            Self::V4 | Self::V4Vad => 1025,
            Self::V4Ctc => ctc_classes(style),
            Self::MultilingualV2(_) => {
                gigastt_core::model::multilingual_v2_abi(style).vocabulary_pieces + 1
            }
        }
    }

    fn default_hint(self) -> LanguageHint {
        match self {
            Self::V4 | Self::V4Vad | Self::V4Ctc => LanguageHint::default(),
            Self::MultilingualV2(hint) => hint,
        }
    }

    const fn audio_ceiling(self) -> u64 {
        match self {
            Self::V4Vad => GIGAAM_VAD_MAX_INPUT_SECONDS,
            _ => 30,
        }
    }

    fn model_id(self, style: TranscriptStyle) -> String {
        let family = self.name().replace('_', "-");
        format!("{family}-{}-{}-fp32", self.head().as_str(), style.as_str())
    }
}
fn style_name(style: TranscriptStyle) -> &'static str {
    style.as_str()
}

/// The loaded decoder and the model capabilities advertised to clients.
struct FileProfile {
    decode: Option<NativeRun>,
    style: TranscriptStyle,
    family: FileFamily,
}

impl FileProfile {
    fn new(decode: NativeRun, style: TranscriptStyle, family: FileFamily) -> Self {
        Self {
            decode: Some(decode),
            style,
            family,
        }
    }
}

impl NativeV4Streaming {
    /// Serve native RNNT without installing a file decoder or a job queue.
    pub async fn serve_only(
        self,
        style: TranscriptStyle,
        config: ServerConfig,
        shutdown: Option<tokio::sync::oneshot::Receiver<()>>,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(!config.limits.jobs_enabled, "jobs require a file model");
        FileProfile {
            decode: None,
            style,
            family: FileFamily::V4,
        }
        .serve(config, Some(self), shutdown)
        .await
    }
}

/// Start an explicit, full-context v4 file-only server. No warmup, download,
/// model hot reload, legacy Engine, or automatic streaming fallback.
pub async fn run_v4_files(
    engine: V4Engine,
    style: TranscriptStyle,
    config: ServerConfig,
    shutdown: Option<tokio::sync::oneshot::Receiver<()>>,
) -> anyhow::Result<()> {
    run_v4_files_with_streaming(engine, style, config, None, shutdown).await
}

/// Start the v4 file profile with an optional, explicitly verified native WS pack.
pub async fn run_v4_files_with_streaming(
    engine: V4Engine,
    style: TranscriptStyle,
    config: ServerConfig,
    streaming: Option<NativeV4Streaming>,
    shutdown: Option<tokio::sync::oneshot::Receiver<()>>,
) -> anyhow::Result<()> {
    FileProfile::new(
        Arc::new(move |body, limit, _, flag| {
            engine
                .transcribe_bytes_with_limit(body, style, Some(flag), limit)
                .map(v4_result)
        }),
        style,
        FileFamily::V4,
    )
    .serve(config, streaming, shutdown)
    .await
}

/// Start raw v4 RNNT server files with the verified GigaAM VAD sidecar.
/// The optional native WebSocket runs its separately verified streaming pack.
pub async fn run_v4_files_with_gigaam_vad(
    engine: V4Engine,
    vad: GigaamVad,
    config: ServerConfig,
    streaming: Option<NativeV4Streaming>,
    shutdown: Option<tokio::sync::oneshot::Receiver<()>>,
) -> anyhow::Result<()> {
    FileProfile::new(
        Arc::new(move |body, limit, _, flag| {
            engine
                .transcribe_bytes_with_gigaam_vad(body, &vad, Some(flag), limit)
                .map(|result| result.transcript)
        }),
        TranscriptStyle::Raw,
        FileFamily::V4Vad,
    )
    .serve(config, streaming, shutdown)
    .await
}

pub async fn run_v4_ctc_files(
    engine: V4CtcEngine,
    style: TranscriptStyle,
    config: ServerConfig,
    shutdown: Option<tokio::sync::oneshot::Receiver<()>>,
) -> anyhow::Result<()> {
    run_v4_ctc_files_with_streaming(engine, style, config, None, shutdown).await
}

/// Start the explicit CTC file server with its own independently verified native pack.
pub async fn run_v4_ctc_files_with_streaming(
    engine: V4CtcEngine,
    style: TranscriptStyle,
    config: ServerConfig,
    streaming: Option<NativeV4Streaming>,
    shutdown: Option<tokio::sync::oneshot::Receiver<()>>,
) -> anyhow::Result<()> {
    FileProfile::new(
        Arc::new(move |body, limit, _, flag| {
            engine
                .transcribe_bytes_with_limit(body, style, Some(flag), limit)
                .map(v4_ctc_result)
        }),
        style,
        FileFamily::V4Ctc,
    )
    .serve(config, streaming, shutdown)
    .await
}

/// Start an explicit Multilingual-v2 full-context file server. REST/SSE/job
/// queries may override the typed startup hint for that request only.
pub async fn run_multilingual_v2_files(
    engine: MultilingualV2Engine,
    style: TranscriptStyle,
    default_hint: LanguageHint,
    config: ServerConfig,
    shutdown: Option<tokio::sync::oneshot::Receiver<()>>,
) -> anyhow::Result<()> {
    run_multilingual_v2_files_with_streaming(engine, style, default_hint, config, None, shutdown)
        .await
}

/// Explicit Multilingual-v2 file profile with a separately verified same-family native streaming pack.
pub async fn run_multilingual_v2_files_with_streaming(
    engine: MultilingualV2Engine,
    style: TranscriptStyle,
    default_hint: LanguageHint,
    config: ServerConfig,
    streaming: Option<NativeV4Streaming>,
    shutdown: Option<tokio::sync::oneshot::Receiver<()>>,
) -> anyhow::Result<()> {
    FileProfile::new(
        Arc::new(move |body, limit, hint, flag| {
            engine
                .transcribe_bytes_with_limit(body, style, hint, Some(flag), limit)
                .map(v4_result)
        }),
        style,
        FileFamily::MultilingualV2(default_hint),
    )
    .serve(config, streaming, shutdown)
    .await
}
