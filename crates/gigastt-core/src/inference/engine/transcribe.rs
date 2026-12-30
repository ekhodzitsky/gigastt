//! File request routing, optional speaker assignment and final text formatting.
use super::*;
use std::sync::{OnceLock, atomic::Ordering};
use std::time::Instant;

pub(super) struct FileRequest<'a> {
    pub(super) options: DecodeOptions<'a>,
    pub(super) diarize: bool,
    pub(super) diar_sink: Option<&'a OnceLock<DiarizationOutcome>>,
    #[cfg(feature = "file-decode")]
    pub(super) max_audio_secs: Option<f64>,
}

fn partial_updates(sink: &crate::inference::TranscriptSnapshot) -> impl Fn(WordUpdate) + '_ {
    let publisher = std::cell::RefCell::new(super::super::state::SnapshotPublisher::default());
    move |update| {
        publisher.borrow_mut().publish(
            sink,
            update.retained,
            update.words,
            update.channel,
            now_timestamp(),
        )
    }
}

impl Engine {
    /// Unified file-transcription entry point. Prefer this over the
    /// combinatorial `transcribe_*` wrappers when building new call sites.
    pub fn transcribe_request(
        &self,
        req: TranscribeRequest<'_>,
        triplet: &mut SessionTriplet,
    ) -> Result<TranscribeResult, GigasttError> {
        let abort = req
            .abort
            .clone()
            .map(|flag| move || flag.load(Ordering::Relaxed));
        // Release also publishes routing metadata established before the first decode.
        let progress = req
            .progress
            .clone()
            .map(|counter| move |n| counter.store(n, Ordering::Release));
        let partial = req.partial.as_deref().map(partial_updates);
        let ctl = DecodeControls {
            abort: abort.as_ref().map(|f| f as &(dyn Fn() -> bool + Sync)),
            on_progress: progress.as_ref().map(|f| f as &dyn Fn(u64)),
            on_partial: partial.as_ref().map(|f| f as PartialSink),
            file_zero_context: req.file_zero_context,
        };
        ctl.check_abort()?;
        self.check_source(&req)?;
        let request = FileRequest {
            options: DecodeOptions {
                overrides: &req.overrides,
                hotwords: req.hotwords,
                ctl,
            },
            diarize: req.diarization,
            diar_sink: req.diarization_outcome.as_deref(),
            #[cfg(feature = "file-decode")]
            max_audio_secs: req.max_audio_secs,
        };
        self.transcribe_source(req.source, triplet, request)
    }

    fn check_source(&self, req: &TranscribeRequest<'_>) -> Result<(), GigasttError> {
        req.validate_source_budget()?;
        if req.file_zero_context {
            self.validate_file_zero_context()?;
            #[cfg(feature = "file-decode")]
            let native_file = matches!(
                &req.source,
                TranscribeSource::Bytes(_) | TranscribeSource::Path(_)
            );
            #[cfg(not(feature = "file-decode"))]
            let native_file = false;
            if !native_file
                || req.diarization
                || req.overrides.vad == Some(true)
                || req
                    .hotwords
                    .is_some_and(|hotwords| !hotwords.phrases.is_empty())
            {
                return Err(GigasttError::InvalidInput {
                    message: "File zero context requires native mono files without diarization, VAD or hotwords".into(),
                });
            }
        }

        Ok(())
    }

    fn transcribe_source(
        &self,
        source: TranscribeSource<'_>,
        triplet: &mut SessionTriplet,
        request: FileRequest<'_>,
    ) -> Result<TranscribeResult, GigasttError> {
        #[cfg(feature = "file-decode")]
        use super::file_stream::Recording;
        match source {
            #[cfg(feature = "file-decode")]
            TranscribeSource::Path(path) => {
                self.transcribe_recording(Recording::Path(path), triplet, request)
            }
            #[cfg(feature = "file-decode")]
            TranscribeSource::Bytes(data) => {
                self.transcribe_recording(Recording::Bytes(data), triplet, request)
            }
            TranscribeSource::Samples(samples) => {
                self.transcribe_samples_with_overrides(samples, triplet, request)
            }
            #[cfg(feature = "file-decode")]
            TranscribeSource::ChannelStreams { data, channels } => self.transcribe_channel_streams(
                super::channels::ChannelFile {
                    data,
                    channels,
                    limit: request.max_audio_secs,
                },
                triplet,
                request.options,
            ),
            TranscribeSource::Channels(channels) => {
                self.transcribe_channels_inner(channels, triplet, request.options)
            }
        }
    }

    /// Run the full mel + encoder + RNN-T decode pipeline on an already-decoded
    /// 16 kHz f32 sample buffer. Shared tail of [`Engine::transcribe_request`]
    /// for mono sources (and unit tests).
    pub(crate) fn transcribe_samples(
        &self,
        float_samples: &[f32],
        triplet: &mut SessionTriplet,
    ) -> Result<TranscribeResult, GigasttError> {
        self.transcribe_request(
            TranscribeRequest::new(TranscribeSource::Samples(float_samples)),
            triplet,
        )
    }

    pub(super) fn transcribe_samples_with_overrides(
        &self,
        samples: &[f32],
        triplet: &mut SessionTriplet,
        request: FileRequest<'_>,
    ) -> Result<TranscribeResult, GigasttError> {
        let ctl = request.options.ctl;
        ctl.check_abort()?;
        let start = Instant::now();
        let duration_s = samples.len() as f64 / 16000.0;
        let mut words = self.decode_words_for_samples(samples, triplet, request.options)?;
        ctl.check_abort()?;
        if request.diarize {
            let outcome = self.label_speakers(samples, &mut words, ctl)?;
            if let Some(sink) = request.diar_sink {
                let _ = sink.set(outcome);
            }
        }
        let result = self.finish_transcribe_result(words, duration_s, request.options)?;
        self.log_file_completion(duration_s, start.elapsed().as_secs_f64());
        Ok(result)
    }

    #[cfg(feature = "diarization")]
    fn label_speakers(
        &self,
        samples: &[f32],
        words: &mut [WordInfo],
        ctl: DecodeControls<'_>,
    ) -> Result<DiarizationOutcome, GigasttError> {
        let encoder = self
            .speaker_encoder
            .as_ref()
            .and_then(|lazy| lazy.get_or_load());
        ctl.check_abort()?;
        let outcome = if let Some(enc) = encoder {
            match diarization::run_offline_with_abort(&enc, samples, ctl.abort) {
                Ok(turns) => {
                    ctl.check_abort()?;
                    let speakers = turns
                        .iter()
                        .map(|t| t.speaker)
                        .collect::<std::collections::BTreeSet<_>>()
                        .len();
                    tracing::info!(turns = turns.len(), speakers, "offline diarization turns");
                    diarization::assign_speakers_by_midpoint(&turns, words);
                    DiarizationOutcome::Applied
                }
                Err(diarization::OfflineRunError::Cancelled) => {
                    return Err(GigasttError::Cancelled);
                }
                Err(diarization::OfflineRunError::Declined(reason)) => reason,
            }
        } else {
            DiarizationOutcome::NoSpeakerModel
        };
        ctl.check_abort()?;
        Ok(outcome)
    }

    #[cfg(not(feature = "diarization"))]
    fn label_speakers(
        &self,
        _: &[f32],
        _: &mut [WordInfo],
        _: DecodeControls<'_>,
    ) -> Result<DiarizationOutcome, GigasttError> {
        Ok(DiarizationOutcome::NoSpeakerModel)
    }

    fn log_file_completion(&self, duration_s: f64, wall_s: f64) {
        let rtf = if duration_s > 0.0 {
            wall_s / duration_s
        } else {
            0.0
        };
        let encoder_label = if self.int8 { "int8" } else { "fp32" };
        let backend_label = if cfg!(feature = "candle") {
            "candle"
        } else if cfg!(feature = "ane") {
            "ane"
        } else if cfg!(feature = "coreml") {
            "coreml"
        } else if cfg!(feature = "cuda") {
            "cuda"
        } else {
            "cpu"
        };
        tracing::info!(
            audio_s = format_args!("{duration_s:.2}"),
            wall_s = format_args!("{wall_s:.2}"),
            rtf = format_args!("{rtf:.3}"),
            encoder = format_args!("{encoder_label}/{backend_label}"),
            "transcribe complete"
        );
    }

    /// Build the final [`TranscribeResult`] from raw words: join text, apply ITN,
    /// and apply punctuation restoration. Word-level timing is left untouched.
    /// Per-request overrides win over engine defaults; a `None` override keeps
    /// the boot policy.
    pub(super) fn finish_transcribe_result(
        &self,
        words: Vec<WordInfo>,
        duration_s: f64,
        options: DecodeOptions<'_>,
    ) -> Result<TranscribeResult, GigasttError> {
        let DecodeOptions { overrides, ctl, .. } = options;
        ctl.check_abort()?;
        let text: String = words
            .iter()
            .map(|w| w.word.as_str())
            .collect::<Vec<_>>()
            .join(" ");

        // Optional ITN then punctuation. Per-request override wins over the
        // engine default; `None` keeps the boot policy. Word-level timing is
        // left untouched — only the joined `text` is rewritten.
        let text = self.apply_text_postprocess(
            text,
            Postprocess {
                itn: overrides.itn.unwrap_or(self.itn),
                punctuation: overrides.punctuation.unwrap_or(true),
            },
            ctl,
        )?;

        ctl.check_abort()?;
        Ok(TranscribeResult {
            text,
            confidence: aggregate_confidence(&words),
            words,
            duration_s,
        })
    }
}
