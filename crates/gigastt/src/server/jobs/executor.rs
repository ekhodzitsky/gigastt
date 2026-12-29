//! Production job executor (decode + inference + progress).

use arc_swap::ArcSwap;
use axum::body::Bytes;
use gigastt_core::inference::audio::{TelephonyCodec, probe_duration_bytes};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use super::super::config::RuntimeLimits;
use super::super::http::{ExportParams, resolve_file_input};
use super::events::JobEvent;
use super::queue::{JobExecution, broadcast_event};
use super::store::{JobStatus, JobStore};

/// Production executor: decodes audio to size the job, runs inference against
/// the batch pool, and emits timer-based progress events.
#[derive(Clone)]
pub struct RealJobExecutor {
    engine: Arc<ArcSwap<gigastt_core::inference::Engine>>,
    limits: Arc<ArcSwap<RuntimeLimits>>,
    /// Server shutdown signal. A fired token flips the per-run abort flag so an
    /// in-flight job releases its triplet at the next window during a drain.
    shutdown: tokio_util::sync::CancellationToken,
    file_zero_context: bool,
}

impl RealJobExecutor {
    /// Create an executor bound to the live engine, runtime limits, and the
    /// server shutdown token.
    pub fn new(
        engine: Arc<ArcSwap<gigastt_core::inference::Engine>>,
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
}

pub(super) const FILE_ZERO_CONTEXT_PARAMS_ERROR: &str =
    "File zero context requires mono routing without VAD, diarization, split channels or hotwords.";

pub(super) fn validate_file_zero_context_params(params: &ExportParams) -> anyhow::Result<()> {
    if params.channels.as_deref() == Some("split")
        || params.diarization == Some(true)
        || params.vad == Some(true)
        || super::super::http::hotwords_from_export_params(params)
            .is_some_and(|hotwords| !hotwords.phrases.is_empty())
    {
        return Err(gigastt_core::error::GigasttError::InvalidInput {
            message: FILE_ZERO_CONTEXT_PARAMS_ERROR.into(),
        }
        .into());
    }
    Ok(())
}

impl JobExecution for RealJobExecutor {
    async fn execute(
        &self,
        id: &str,
        store: Arc<dyn JobStore>,
        body: Bytes,
        params: ExportParams,
    ) -> anyhow::Result<gigastt_core::inference::TranscribeResult> {
        let engine = self.engine.load_full();
        let limits = self.limits.load();

        if self.file_zero_context {
            validate_file_zero_context_params(&params)?;
        }

        let raw_codec = resolve_file_input(&params)
            .map_err(|_| anyhow::anyhow!("Invalid input: incompatible audio parameters"))?;
        let total_seconds = if let Some((codec, rate)) = raw_codec {
            // G.722 carries two 16 kHz samples per byte, including with the 8 kHz SDP clock.
            let bytes_per_sec = match codec {
                TelephonyCodec::G722 => 8000,
                _ => rate,
            };
            body.len() as f64 / f64::from(bytes_per_sec)
        } else {
            // Only probe container headers. Unknown duration keeps progress at zero percent.
            let bytes = body.clone();
            tokio::task::spawn_blocking(move || probe_duration_bytes(bytes))
                .await
                .map_err(|e| anyhow::anyhow!("audio probe task panicked: {e}"))?
                .ok()
                .flatten()
                .unwrap_or(0.0)
        };
        let _ = store
            .update(id, Box::new(move |j| j.total_seconds = total_seconds))
            .await;

        // Validate per-request variant / knob overrides before holding a triplet.
        if !params.matches_variant(engine.variant()) {
            return Err(anyhow::anyhow!("Requested model variant is not loaded"));
        }
        let overrides = super::super::http::overrides_from_export_params(&params);
        if let Err(e) = engine.validate_overrides(&overrides) {
            return Err(anyhow::anyhow!("Invalid input: {}", e.message()));
        }
        let hotwords = super::super::http::hotwords_from_export_params(&params);
        if let Some(ref hw) = hotwords
            && let Err(e) = engine.validate_hotwords(hw)
        {
            return Err(anyhow::anyhow!("Invalid input: {}", e.message()));
        }

        // DELETE and shutdown signal the same abort flag to the blocking decode.
        let abort = Arc::new(AtomicBool::new(false));
        let partial = Arc::new(gigastt_core::inference::TranscriptSnapshot::default());
        let progress = Arc::new(AtomicU64::new(0));
        let progress_channels = Arc::new(AtomicU64::new(1));
        let _ = store
            .update(id, {
                let abort = abort.clone();
                let partial = partial.clone();
                Box::new(move |j| {
                    // Cancellation may have won the race between Start and registration.
                    if matches!(j.status, JobStatus::Cancelled) {
                        abort.store(true, Ordering::Relaxed);
                    }
                    if j.status == JobStatus::Processing {
                        j.abort = Some(abort);
                        j.partial = Some(partial);
                    }
                })
            })
            .await;

        // Dropping the sender also stops publication if the executor is dropped.
        let (stop_progress, stopped) = tokio::sync::oneshot::channel();
        let publisher = ProgressPublisher {
            id: id.to_owned(),
            store: store.clone(),
            samples: progress.clone(),
            channels: progress_channels.clone(),
            total_seconds,
        };
        let progress_handle = tokio::spawn(publisher.run(stopped));

        // Only arm the outcome sink when the caller requested diarization.
        let diar_sink: Option<
            Arc<std::sync::OnceLock<gigastt_core::inference::DiarizationOutcome>>,
        > = (params.diarization == Some(true)).then(|| Arc::new(std::sync::OnceLock::new()));

        // Capture early returns so every inference exit cancels and joins the publisher.
        let inference_result: anyhow::Result<gigastt_core::inference::TranscribeResult> = async {
            let guard = tokio::time::timeout(
                std::time::Duration::from_secs(limits.pool_checkout_timeout_secs),
                engine.pool_for_batch().checkout(),
            )
            .await
            .map_err(|_| anyhow::anyhow!("pool checkout timed out"))?
            .map_err(|_| anyhow::anyhow!("pool closed"))?;
            let mut reservation = guard.into_owned();

            let inference_timeout_secs = limits.inference_timeout_secs;
            let span = tracing::Span::current();
            let file_opts = super::super::file_transcribe::FileTranscribeOpts {
                overrides,
                hotwords,
                split_channels: params.channels.as_deref() == Some("split"),
                diarization: params.diarization == Some(true),
                raw_codec,
                abort: Some(abort.clone()),
                partial: Some(partial),
                progress: Some(progress.clone()),
                progress_channels: Some(progress_channels),
                // Preserve the same speaker availability notice as synchronous requests.
                diarization_outcome: diar_sink.clone(),
                max_audio_secs: limits.max_audio_secs_opt(),
                file_zero_context: self.file_zero_context,
            };
            let handle = tokio::task::spawn_blocking(move || {
                let _enter = span.enter();
                super::super::file_transcribe::run_file_transcribe_blocking(
                    &engine,
                    body,
                    &mut reservation,
                    &file_opts,
                )
            });

            // The REST watchdog resets on progress and aborts in-flight work on shutdown.
            match super::super::transcription_control::await_transcription_watchdog(
                handle,
                &progress,
                &abort,
                inference_timeout_secs,
                &self.shutdown,
            )
            .await
            {
                super::super::transcription_control::WatchdogOutcome::Joined(r) => r
                    .map_err(|e| anyhow::anyhow!("spawn_blocking join error: {e}"))?
                    .map_err(anyhow::Error::from),
                super::super::transcription_control::WatchdogOutcome::TimedOut => {
                    Err(anyhow::anyhow!("inference_timeout"))
                }
            }
        }
        .await;

        drop(stop_progress);
        if let Err(error) = progress_handle.await {
            tracing::warn!(
                panicked = error.is_panic(),
                "Job progress publisher stopped unexpectedly"
            );
        }

        // Store the outcome before the worker publishes the transcript.
        // An empty sink leaves no stale value on failed runs.
        if let Some(outcome) = diar_sink.as_ref().and_then(|s| s.get().copied()) {
            let _ = store
                .update(id, Box::new(move |j| j.diarization = Some(outcome)))
                .await;
        }

        inference_result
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
    async fn run(self, mut stopped: tokio::sync::oneshot::Receiver<()>) {
        let mut interval = tokio::time::interval(std::time::Duration::from_millis(500));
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
    let update = Box::new(move |job: &mut super::store::Job| {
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
mod tests {
    use super::progress_fields;

    #[test]
    fn test_unknown_duration_progress_keeps_processed_work() {
        assert_eq!(progress_fields(160_000, 1, 0.0), (10.0, 0));
        assert_eq!(progress_fields(320_000, 2, 0.0), (10.0, 0));
    }

    #[test]
    fn test_channel_completion_is_bounded_and_monotonic() {
        let fields: Vec<_> = [0, 160_000, 320_000, 480_000, 640_000, 800_000]
            .into_iter()
            .map(|n| progress_fields(n, 2, 20.0))
            .collect();
        assert_eq!(
            fields,
            vec![
                (0.0, 0),
                (5.0, 25),
                (10.0, 50),
                (15.0, 75),
                (20.0, 100),
                (20.0, 100)
            ]
        );
    }
}
