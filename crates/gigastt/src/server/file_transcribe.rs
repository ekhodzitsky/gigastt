//! Shared file-transcription core for REST, OpenAI, and jobs.
//!
//! Surfaces keep their own HTTP / progress envelopes; the blocking
//! channels / diarization / hotwords routing lives here so those paths
//! cannot drift.

use super::file_input::ExportParams;
use super::transcription_control::{AbortOnDrop, WatchdogOutcome, await_transcription_watchdog};
use bytes::Bytes;
use gigastt_core::error::GigasttError;
use gigastt_core::inference::audio::{self, TelephonyCodec};
use gigastt_core::inference::{
    Engine, HotwordError, HotwordOverride, OverrideError, OwnedReservation, SessionTriplet,
    TranscribeOverrides, TranscribeRequest, TranscribeResult, TranscribeSource, TranscriptSnapshot,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

pub(super) enum FileOptionError {
    Variant,
    Override(OverrideError),
    Hotwords(HotwordError),
}

/// Options for a single file-transcription run after request validation.
#[derive(Clone, Default)]
pub(super) struct FileTranscribeOpts {
    overrides: TranscribeOverrides,
    hotwords: Option<HotwordOverride>,
    split_channels: bool,
    diarization: bool,
    /// When set, decode the body as raw telephony with legacy PCM16 precision
    /// using bounded PCM for short clips and compact WAV for longer ones.
    raw_codec: Option<(TelephonyCodec, u32)>,
    /// Cooperative-cancellation flag threaded into the engine's token/frame
    /// decode loop. Flipping it (client disconnect, `DELETE /v1/jobs/{id}`,
    /// shutdown, or the no-progress watchdog) ends the run at the next decode step.
    pub abort: Option<Arc<AtomicBool>>,
    pub partial: Option<Arc<TranscriptSnapshot>>,
    /// Progress sink the engine advances after each window with the cumulative
    /// count of processed 16 kHz samples. The server watchdog reads it to reset
    /// its no-progress deadline and to drive a real job progress bar.
    pub progress: Option<Arc<AtomicU64>>,
    /// Actual number of independently decoded channels (one for mono fallback).
    /// Jobs divide sample work by this count for completion presentation; the
    /// watchdog reads the unscaled sample counter so no work increments vanish.
    pub progress_channels: Option<Arc<AtomicU64>>,
    /// Write-once sink for the offline-diarization outcome. When set (with
    /// `diarization = true`), the engine records why speakers were or were not
    /// labeled so a surface can turn a `?diarization=true` request that produced
    /// no labels into a capability notice instead of an all-empty-speaker
    /// transcript. `None` records nothing.
    pub diarization_outcome:
        Option<Arc<std::sync::OnceLock<gigastt_core::inference::DiarizationOutcome>>>,
    /// Opt-in operator length limit from `--max-audio-secs` (`None` = unlimited).
    /// Threaded into the engine's per-window decode and the `channels=split`
    /// decode; the whole-buffer decoders clamp it to their fixed safety ceiling.
    max_audio_secs: Option<f64>,
    pub file_zero_context: bool,
}

impl FileTranscribeOpts {
    /// Validate recognition settings after codec checks, before pool checkout.
    pub(super) fn validated(
        params: &ExportParams,
        engine: &Engine,
        raw_codec: Option<(TelephonyCodec, u32)>,
        max_audio_secs: Option<f64>,
    ) -> Result<Self, FileOptionError> {
        if let Some(name) = &params.variant
            && name.parse().ok() != Some(engine.variant())
        {
            return Err(FileOptionError::Variant);
        }
        let overrides = TranscribeOverrides {
            punctuation: params.punctuation,
            itn: params.itn,
            vad: params.vad,
        };
        engine
            .validate_overrides(&overrides)
            .map_err(FileOptionError::Override)?;
        let hotwords = params.hotwords();
        if let Some(ref hw) = hotwords {
            engine
                .validate_hotwords(hw)
                .map_err(FileOptionError::Hotwords)?;
        }
        Ok(Self {
            overrides,
            hotwords,
            split_channels: params.channels.as_deref() == Some("split"),
            diarization: params.diarization == Some(true),
            raw_codec,
            max_audio_secs,
            ..Self::default()
        })
    }

    /// Shared engine request context for every audio-routing branch.
    fn request<'a>(&'a self, source: TranscribeSource<'a>) -> TranscribeRequest<'a> {
        // Channel speaker labels take precedence over offline diarization,
        // including when the split request falls back to mono.
        let diarization = self.diarization && !self.split_channels;
        TranscribeRequest::new(source)
            .with_overrides(self.overrides)
            .with_hotwords(self.hotwords.as_ref())
            .with_diarization(diarization)
            .with_diarization_outcome(if self.split_channels {
                None
            } else {
                self.diarization_outcome.clone()
            })
            .with_abort(self.abort.clone())
            .with_partial(self.partial.clone())
            .with_progress(self.progress.clone())
            .with_max_audio_secs(self.max_audio_secs)
            .with_file_zero_context(self.file_zero_context)
    }
}

/// Map a core decode `anyhow::Error` to a typed [`GigasttError`], preserving a
/// typed `AudioTooLong` (so the HTTP layer answers 413 `audio_too_long` instead
/// of a generic 422) rather than flattening every decode failure into
/// `InvalidAudio`. Mirrors the core-internal seam the engine uses.
pub(crate) fn map_decode_error(e: anyhow::Error) -> GigasttError {
    match e.downcast::<GigasttError>() {
        Ok(g) => g,
        Err(e) => GigasttError::InvalidAudio {
            reason: format!("{e:#}"),
        },
    }
}

// Longer clips use compact PCM16 WAV and the bounded window decoder.
const RAW_PCM_MAX_SAMPLES: usize = 30 * 16_000;

#[derive(Debug)]
enum PreparedRawAudio {
    Samples(Vec<f32>),
    Wav(Vec<u8>),
}

fn check_abort(abort: Option<&(dyn Fn() -> bool + Sync)>) -> Result<(), GigasttError> {
    if abort.is_some_and(|abort| abort()) {
        return Err(GigasttError::Cancelled);
    }
    Ok(())
}

/// Preserve the former WAV precision without doubling long-clip retained storage.
fn prepare_raw_audio(
    body: &[u8],
    (codec, sample_rate): (TelephonyCodec, u32),
    max_audio_secs: Option<f64>,
    abort: Option<&(dyn Fn() -> bool + Sync)>,
) -> Result<PreparedRawAudio, GigasttError> {
    let mut samples = audio::decode_telephony_raw_bounded_with_abort(
        body,
        codec,
        sample_rate,
        max_audio_secs,
        abort,
    )
    .map_err(map_decode_error)?;
    if samples.len() > RAW_PCM_MAX_SAMPLES {
        check_abort(abort)?;
        // Encode original samples exactly once; quantizing before encoding
        // would apply the legacy 32767 multiplier twice.
        let wav = audio::encode_wav_pcm16(&samples, 16000);
        check_abort(abort)?;
        return Ok(PreparedRawAudio::Wav(wav));
    }
    for chunk in samples.chunks_mut(4096) {
        check_abort(abort)?;
        audio::quantize_wav_pcm16_in_place(chunk);
    }
    check_abort(abort)?;
    Ok(PreparedRawAudio::Samples(samples))
}

/// The blocking worker keeps the upload and its engine's slot until it exits.
pub(super) struct AdmittedFile {
    pub engine: Arc<Engine>,
    pub reservation: OwnedReservation<SessionTriplet>,
    pub body: Bytes,
    pub opts: FileTranscribeOpts,
}

pub(super) struct FileCompletion {
    pub outcome: WatchdogOutcome<Result<TranscribeResult, GigasttError>>,
    pub partial: Arc<TranscriptSnapshot>,
    pub start: std::time::Instant,
}

impl AdmittedFile {
    pub(super) async fn run(
        mut self,
        tracker: &tokio_util::task::TaskTracker,
        shutdown: &tokio_util::sync::CancellationToken,
        timeout_secs: u64,
    ) -> FileCompletion {
        let abort = Arc::new(AtomicBool::new(false));
        let partial = Arc::new(TranscriptSnapshot::default());
        let progress = Arc::new(AtomicU64::new(0));
        self.opts.abort = Some(abort.clone());
        self.opts.partial = Some(partial.clone());
        self.opts.progress = Some(progress.clone());
        // A dropped request signals cancellation; the tracker still supervises the worker.
        let _abort_guard = AbortOnDrop(abort.clone());
        let start = std::time::Instant::now();
        let span = tracing::Span::current();
        let handle = tracker.spawn_blocking(move || {
            let _enter = span.enter();
            run_file_transcribe_blocking(&self.engine, self.body, &mut self.reservation, &self.opts)
        });
        let outcome =
            await_transcription_watchdog(handle, &progress, &abort, timeout_secs, shutdown).await;
        FileCompletion {
            outcome,
            partial,
            start,
        }
    }
}

/// Blocking file transcription against a reserved triplet.
///
/// Callers own admission and timeouts. Keep the reservation outside the unwind
/// boundary so the worker can return it to the pool after a panic.
pub(crate) fn run_file_transcribe_blocking(
    engine: &Engine,
    body: Bytes,
    reservation: &mut OwnedReservation<SessionTriplet>,
    opts: &FileTranscribeOpts,
) -> Result<TranscribeResult, GigasttError> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        with_file_transcribe_request(body, opts, engine.has_vad(), |request| {
            engine.transcribe_request(request, reservation)
        })
    }))
    .unwrap_or_else(|_| {
        tracing::error!("Panic during file transcription");
        // The jobs queue recognizes this error as retryable.
        Err(GigasttError::Inference {
            source: anyhow::anyhow!("Inference thread panicked").into(),
        })
    })
}

/// Route the audio while keeping the request visible at the engine boundary.
fn with_file_transcribe_request<T>(
    body: Bytes,
    opts: &FileTranscribeOpts,
    has_vad: bool,
    transcribe: impl FnOnce(TranscribeRequest<'_>) -> Result<T, GigasttError>,
) -> Result<T, GigasttError> {
    let flag = opts.abort.as_deref();
    let cancelled = || flag.is_some_and(|f| f.load(Ordering::Relaxed));
    let abort: Option<&(dyn Fn() -> bool + Sync)> = flag.map(|_| &cancelled as _);
    check_abort(abort)?;
    // Keep the original Bytes (and upload admission) alive until inference exits.
    let run = |source: TranscribeSource<'_>| {
        let request = opts.request(source);
        check_abort(abort)?;
        transcribe(request)
    };
    if let Some(channels) = &opts.progress_channels {
        channels.store(1, Ordering::Relaxed);
    }
    if let Some(raw) = opts.raw_codec {
        let prepared = prepare_raw_audio(&body, raw, opts.max_audio_secs, abort)?;
        if opts.split_channels {
            tracing::warn!(
                "channels=split requested for raw mono audio; falling back to mono transcription"
            );
        }
        return match prepared {
            PreparedRawAudio::Samples(samples) => run(TranscribeSource::Samples(&samples)),
            PreparedRawAudio::Wav(wav) => run(TranscribeSource::Bytes(wav.into())),
        };
    }
    check_abort(abort)?;
    if !opts.split_channels {
        return run(TranscribeSource::Bytes(body.clone()));
    }
    let use_vad = has_vad && opts.overrides.vad.unwrap_or(true);
    let prepared = prepare_channels(&body, opts, use_vad, abort)?;
    run(channel_source(&body, &prepared))
}

/// Scan once for the streaming path. VAD needs resident channels and reuses
/// the scan's decoded samples whenever available.
fn prepare_channels(
    body: &Bytes,
    opts: &FileTranscribeOpts,
    use_vad: bool,
    abort: Option<&(dyn Fn() -> bool + Sync)>,
) -> Result<audio::PreparedChannels, GigasttError> {
    let limit = opts.max_audio_secs;
    let mut prepared = if use_vad {
        audio::prepare_channels_for_vad_with_abort(body.clone(), limit, abort)
            .map_err(map_decode_error)?
    } else {
        audio::PreparedChannels {
            scan: audio::scan_channels_with_abort(body.clone(), limit, abort)
                .map_err(map_decode_error)?,
            decoded: None,
        }
    };
    if prepared.scan.mono_fallback_reason().is_some() {
        return Ok(prepared);
    }
    if let Some(channels) = &opts.progress_channels {
        channels.store(prepared.scan.channels as u64, Ordering::Relaxed);
    }
    if use_vad && prepared.decoded.is_none() {
        prepared.decoded = Some(
            audio::decode_audio_bytes_shared_channels_bounded_with_abort(
                body.clone(),
                limit,
                abort,
            )
            .map_err(map_decode_error)?,
        );
    }
    Ok(prepared)
}

fn channel_source<'a>(body: &Bytes, prepared: &'a audio::PreparedChannels) -> TranscribeSource<'a> {
    let scan = &prepared.scan;
    if let Some(reason) = scan.mono_fallback_reason() {
        tracing::warn!(
            "channels=split requested but {reason} detected; falling back to mono transcription"
        );
        return TranscribeSource::Bytes(body.clone());
    }
    match &prepared.decoded {
        Some(channels) => TranscribeSource::Channels(channels),
        None => TranscribeSource::ChannelStreams {
            data: body.clone(),
            channels: scan.channels,
        },
    }
}

#[cfg(test)]
mod tests;
