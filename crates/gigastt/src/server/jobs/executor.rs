//! Production job executor (decode + inference + progress).

use arc_swap::ArcSwap;
use bytes::Bytes;
use gigastt_core::error::GigasttError;
use gigastt_core::inference::audio::{TelephonyCodec, probe_duration_bytes};
use gigastt_core::inference::{Engine, OwnedReservation, SessionTriplet, TranscribeResult};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use tokio::time::{Duration, timeout};

use super::super::config::RuntimeLimits;
use super::super::file_input::ExportParams;
use super::super::file_transcribe::{
    FileOptionError, FileTranscribeOpts, run_file_transcribe_blocking,
};
use super::super::transcription_control::{WatchdogOutcome, await_transcription_watchdog};
use super::events::JobEvent;
use super::queue::{JobExecution, broadcast_event};
use super::store::{Job, JobStatus, JobStore};

/// Batch inference executor with timer-based progress.
#[derive(Clone)]
pub struct RealJobExecutor {
    engine: Arc<ArcSwap<Engine>>,
    limits: Arc<ArcSwap<RuntimeLimits>>,
    /// Abort in-flight inference at the next window during shutdown.
    shutdown: tokio_util::sync::CancellationToken,
    file_zero_context: bool,
}

impl RealJobExecutor {
    /// Bind to the live engine, runtime limits and server shutdown token.
    pub fn new(
        engine: Arc<ArcSwap<Engine>>,
        limits: Arc<ArcSwap<RuntimeLimits>>,
        shutdown: tokio_util::sync::CancellationToken,
    ) -> Self {
        Self {
            engine,
            limits,
            shutdown,
            file_zero_context: false,
        }
    }

    pub(crate) fn with_file_zero_context(mut self, enabled: bool) -> Self {
        self.file_zero_context = enabled;
        self
    }

    async fn reserve_batch(
        &self,
        engine: &Engine,
        abort: &AtomicBool,
        seconds: u64,
    ) -> anyhow::Result<OwnedReservation<SessionTriplet>> {
        let cancelled = async {
            while !abort.load(Ordering::Relaxed) {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        };
        let slot = super::super::checkout::reserve(engine.pool_for_batch());
        let result = tokio::select! {
            biased;
            _ = self.shutdown.cancelled() => return Err(GigasttError::Cancelled.into()),
            _ = cancelled => return Err(GigasttError::Cancelled.into()),
            result = timeout(Duration::from_secs(seconds), slot) => result,
        };
        // DELETE can race the handoff between polls of the abort flag.
        if abort.load(Ordering::Relaxed) || self.shutdown.is_cancelled() {
            return Err(GigasttError::Cancelled.into());
        }
        result.map_err(|_| anyhow::anyhow!("pool checkout timed out"))?
    }
}

pub(super) const FILE_ZERO_CONTEXT_PARAMS_ERROR: &str =
    "File zero context requires mono routing without VAD, diarization, split channels or hotwords.";

pub(super) fn validate_file_zero_context_params(params: &ExportParams) -> anyhow::Result<()> {
    if params.channels.as_deref() == Some("split")
        || params.diarization == Some(true)
        || params.vad == Some(true)
        || params
            .hotwords()
            .is_some_and(|hotwords| !hotwords.phrases.is_empty())
    {
        let message = FILE_ZERO_CONTEXT_PARAMS_ERROR.into();
        return Err(GigasttError::InvalidInput { message }.into());
    }
    Ok(())
}

async fn prepare_file(
    params: &ExportParams,
    body: &Bytes,
    engine: &Engine,
    limits: &RuntimeLimits,
) -> anyhow::Result<(FileTranscribeOpts, f64)> {
    let invalid = |reason: &str| anyhow::anyhow!("Invalid input: {reason}");
    let raw = params
        .raw_codec()
        .map_err(|_| invalid("incompatible audio parameters"))?;
    let duration = if let Some((codec, rate)) = raw {
        // G.722 carries two 16 kHz samples per byte even with the 8 kHz SDP clock.
        let bytes_per_sec = match codec {
            TelephonyCodec::G722 => 8000,
            _ => rate,
        };
        body.len() as f64 / f64::from(bytes_per_sec)
    } else {
        // Probe only headers. Unknown duration keeps progress at zero percent.
        let bytes = body.clone();
        tokio::task::spawn_blocking(move || probe_duration_bytes(bytes))
            .await
            .map_err(|e| anyhow::anyhow!("audio probe task panicked: {e}"))?
            .ok()
            .flatten()
            .unwrap_or(0.0)
    };
    let opts = FileTranscribeOpts::validated(params, engine, raw, limits.max_audio_secs_opt())
        .map_err(|error| match error {
            FileOptionError::Variant => anyhow::anyhow!("Requested model variant is not loaded"),
            FileOptionError::Override(e) => invalid(e.message()),
            FileOptionError::Hotwords(e) => invalid(e.message()),
        })?;
    Ok((opts, duration))
}

struct Attempt {
    engine: Arc<Engine>,
    body: Bytes,
    opts: FileTranscribeOpts,
    abort: Arc<AtomicBool>,
    progress: Arc<AtomicU64>,
}

impl Attempt {
    async fn register(&mut self, publisher: &ProgressPublisher) -> anyhow::Result<()> {
        let duration = publisher.total_seconds;
        let abort = self.abort.clone();
        let partial = Arc::new(gigastt_core::inference::TranscriptSnapshot::default());
        self.opts.partial = Some(partial.clone());
        self.opts.progress_channels = Some(publisher.channels.clone());
        let update = Box::new(move |job: &mut Job| match job.status {
            JobStatus::Cancelled => abort.store(true, Ordering::Relaxed),
            JobStatus::Processing => {
                job.total_seconds = duration;
                job.abort = Some(abort);
                job.partial = Some(partial);
            }
            _ => {}
        });
        publisher.store.update(&publisher.id, update).await
    }

    async fn run(
        mut self,
        executor: &RealJobExecutor,
        limits: &RuntimeLimits,
    ) -> anyhow::Result<TranscribeResult> {
        let wait = limits.pool_checkout_timeout_secs;
        let mut reservation = executor
            .reserve_batch(&self.engine, &self.abort, wait)
            .await?;
        let seconds = limits.inference_timeout_secs;
        let span = tracing::Span::current();
        self.opts.abort = Some(self.abort.clone());
        self.opts.progress = Some(self.progress.clone());
        self.opts.file_zero_context = executor.file_zero_context;
        let handle = tokio::task::spawn_blocking(move || {
            let _enter = span.enter();
            run_file_transcribe_blocking(&self.engine, self.body, &mut reservation, &self.opts)
        });

        let shutdown = &executor.shutdown;
        match await_transcription_watchdog(handle, &self.progress, &self.abort, seconds, shutdown)
            .await
        {
            WatchdogOutcome::Joined(r) => r
                .map_err(|e| anyhow::anyhow!("spawn_blocking join error: {e}"))?
                .map_err(anyhow::Error::from),
            WatchdogOutcome::TimedOut => Err(anyhow::anyhow!("inference_timeout")),
        }
    }
}

impl JobExecution for RealJobExecutor {
    async fn execute(
        &self,
        id: &str,
        store: Arc<dyn JobStore>,
        body: Bytes,
        params: ExportParams,
    ) -> anyhow::Result<TranscribeResult> {
        let engine = self.engine.load_full();
        let limits = self.limits.load();
        if self.file_zero_context {
            validate_file_zero_context_params(&params)?;
        }
        let (opts, total_seconds) = prepare_file(&params, &body, &engine, &limits).await?;
        let mut attempt = Attempt {
            engine,
            body,
            opts,
            abort: Arc::default(),
            progress: Arc::default(),
        };
        let publisher = ProgressPublisher {
            id: id.to_owned(),
            store: store.clone(),
            samples: attempt.progress.clone(),
            channels: Arc::new(AtomicU64::new(1)),
            total_seconds,
        };
        attempt.register(&publisher).await?;
        let diar_sink = (params.diarization == Some(true)).then(Arc::default);
        attempt.opts.diarization_outcome = diar_sink.clone();
        let result = publisher.during(attempt.run(self, &limits)).await;
        if let Some(outcome) = diar_sink.and_then(|sink| sink.get().copied()) {
            // This optional notice must not discard an already decoded transcript.
            let save = Box::new(move |job: &mut Job| job.diarization = Some(outcome));
            if store.update(id, save).await.is_err() {
                tracing::warn!(job_id = %id, "Failed to persist job diarization outcome");
            }
        }
        result
    }
}

struct ProgressPublisher {
    id: String,
    store: Arc<dyn JobStore>,
    samples: Arc<AtomicU64>,
    channels: Arc<AtomicU64>,
    total_seconds: f64,
}

impl ProgressPublisher {
    async fn during<T>(self, inference: impl Future<Output = T>) -> T {
        // Dropping this sender on cancellation also retires the publisher.
        let (stop, stopped) = tokio::sync::oneshot::channel();
        let handle = tokio::spawn(self.run(stopped));
        let result = inference.await;
        drop(stop);
        if let Err(error) = handle.await {
            let panicked = error.is_panic();
            tracing::warn!(panicked, "Job progress publisher stopped unexpectedly");
        }
        result
    }

    async fn run(self, mut stopped: tokio::sync::oneshot::Receiver<()>) {
        let mut interval = tokio::time::interval(Duration::from_millis(500));
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let mut warned = false;
        loop {
            tokio::select! {
                biased;
                _ = &mut stopped => break,
                _ = interval.tick() => {}
            }
            // Acquire samples first so the engine's channel count is visible.
            let fields = progress_fields(
                self.samples.load(Ordering::Acquire),
                self.channels.load(Ordering::Relaxed),
                self.total_seconds,
            );
            publish_progress(&*self.store, &self.id, fields, &mut warned).await;
        }
    }
}

async fn publish_progress(
    store: &dyn JobStore,
    id: &str,
    (processed_seconds, percent): (f64, u32),
    warned: &mut bool,
) {
    let update = Box::new(move |job: &mut Job| {
        if job.status == JobStatus::Processing {
            job.processed_seconds = processed_seconds;
        }
    });
    let updated = store.update(id, update).await;
    let event = JobEvent::Progress {
        percent,
        processed_seconds,
    };
    let published = broadcast_event(store, id, event).await;
    if !*warned && (updated.is_err() || !published) {
        tracing::warn!(
            update_failed = updated.is_err(),
            publish_failed = !published,
            "Job progress update failed"
        );
        *warned = true;
    }
}

fn progress_fields(samples: u64, channels: u64, total: f64) -> (f64, u32) {
    let processed = samples as f64 / 16_000.0 / channels.max(1) as f64;
    let processed = if total > 0.0 {
        processed.min(total)
    } else {
        processed
    };
    let percent = if total > 0.0 {
        ((processed / total) * 100.0) as u32
    } else {
        0
    };
    (processed, percent)
}

#[cfg(test)]
mod tests;
