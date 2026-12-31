//! Windowed and VAD-region word decoding for [`Engine`].
use super::*;

mod parallel;
mod transcript;
use transcript::WindowTranscript;

#[cfg(test)]
#[path = "words/tests/zero_context.rs"]
mod file_zero_context_tests;
#[cfg(test)]
#[path = "words/tests/publication.rs"]
mod publication_tests;

/// One file or channel owns the primary session and all publication callbacks.
pub(super) struct WordDecoder<'a> {
    engine: &'a Engine,
    triplet: &'a mut SessionTriplet,
    biaser: Option<&'a bias::Biaser>,
    ctl: DecodeControls<'a>,
}

impl Engine {
    pub(super) fn word_decoder<'a>(
        &'a self,
        triplet: &'a mut SessionTriplet,
        biaser: Option<&'a bias::Biaser>,
        ctl: DecodeControls<'a>,
    ) -> WordDecoder<'a> {
        WordDecoder {
            engine: self,
            triplet,
            biaser,
            ctl,
        }
    }

    /// Select request bias once, keeping its owner alive through all windows.
    /// Missing hotwords retain boot bias; an explicit empty list disables it.
    pub(super) fn decode_words_for_samples(
        &self,
        samples: &[f32],
        triplet: &mut SessionTriplet,
        options: DecodeOptions<'_>,
    ) -> Result<Vec<WordInfo>, GigasttError> {
        let DecodeOptions {
            hotwords,
            overrides,
            ctl,
        } = options;
        let request_biaser = hotwords.and_then(|hw| self.build_request_biaser(hw));
        let biaser = self.select_biaser(hotwords, &request_biaser);
        let decoder = self.word_decoder(triplet, biaser, ctl);
        let Some(vad) = self.vad.as_ref().filter(|_| overrides.vad.unwrap_or(true)) else {
            return decoder.decode(samples);
        };
        let abort = ctl.abort.map(|a| a as &dyn Fn() -> bool);
        match vad.speech_regions_with_abort(samples, &self.vad_config, abort) {
            Ok(regions) if !regions.is_empty() => return decoder.speech_regions(samples, &regions),
            // A bad threshold can classify continuous speech as silence.
            Ok(_) => {
                tracing::warn!("VAD found no speech regions; falling back to full/chunked decode")
            }
            Err(e) => {
                // Never hide cancellation by starting another full decode.
                ctl.check_abort()?;
                tracing::warn!("VAD failed, decoding full audio: {e:#}");
            }
        }
        decoder.decode(samples)
    }
}

impl WordDecoder<'_> {
    /// Honor the single-pass cutoff before constructing a window source.
    pub(super) fn decode(self, samples: &[f32]) -> Result<Vec<WordInfo>, GigasttError> {
        let spec = window_spec(self.engine.ane_encoder, self.engine.variant.is_ctc());
        if spec.is_single_pass(samples.len()) {
            return self.single_pass(samples);
        }
        tracing::info!(
            "Long-form chunked decode: {:.1}s in ~{}s windows ({}s overlap, ane={})",
            samples.len() as f64 / 16000.0,
            spec.window() / 16000,
            spec.overlap() / 16000,
            self.engine.ane_encoder,
        );
        self.windows(&mut SliceWindows::new(samples, spec))
    }

    fn single_pass(self, samples: &[f32]) -> Result<Vec<WordInfo>, GigasttError> {
        self.ctl.check_abort()?;
        let (features, num_frames) = self.engine.features.compute(samples);
        tracing::info!("Extracted {} mel frames", num_frames);
        let mut decoder_state = DecoderState::new(self.engine.tokenizer.blank_id());
        let (words, _) = self
            .engine
            .run_inference(
                self.triplet,
                &mut decoder_state,
                InferenceWindow {
                    features: &features,
                    num_frames,
                    biaser: self.biaser,
                    abort: self.ctl.abort,
                    ..Default::default()
                },
            )
            .map_err(|e| GigasttError::Inference { source: e.into() })?;
        self.ctl.publish(&words);
        self.ctl.check_abort()?;
        self.ctl.report(samples.len() as u64);
        Ok(words)
    }

    /// Decode the compressed timeline and map partial and final words back
    /// to the same source clock. An explicit empty partition skips inference.
    pub(super) fn speech_regions(
        self,
        samples: &[f32],
        regions: &[(usize, usize)],
    ) -> Result<Vec<WordInfo>, GigasttError> {
        self.ctl.check_abort()?;
        if regions.is_empty() {
            tracing::info!("VAD found no speech; skipping decode");
            return Ok(Vec::new());
        }
        let speech_len: usize = regions.iter().map(|(s, e)| e - s).sum();
        let mut speech = Vec::with_capacity(speech_len);
        for &(s, e) in regions {
            speech.extend_from_slice(&samples[s..e]);
        }
        tracing::info!(
            "VAD kept {}/{} samples ({} speech region(s))",
            speech_len,
            samples.len(),
            regions.len()
        );
        let publish = |mut update: WordUpdate| {
            remap(&mut update.words, regions);
            self.ctl.publish_update(update);
        };
        let mapped = DecodeControls {
            on_partial: self.ctl.on_partial.map(|_| &publish as &dyn Fn(WordUpdate)),
            ..self.ctl
        };
        let mut words = self
            .engine
            .word_decoder(self.triplet, self.biaser, mapped)
            .decode(&speech)?;
        remap(&mut words, regions);
        Ok(words)
    }

    /// Pull overlapping windows without materializing a whole file. Only
    /// the parallel path copies PCM and tries to claim idle batch slots.
    pub(super) fn windows(
        self,
        windows: &mut dyn PcmWindows,
    ) -> Result<Vec<WordInfo>, GigasttError> {
        self.ctl.check_abort()?;
        let cap = self.engine.file_window_concurrency();
        if cap <= 1 {
            return self.serial(windows, WindowTranscript::default());
        }
        self.maybe_parallel(windows, cap)
    }

    fn serial(
        mut self,
        windows: &mut dyn PcmWindows,
        mut transcript: WindowTranscript,
    ) -> Result<Vec<WordInfo>, GigasttError> {
        loop {
            self.ctl.check_abort()?;
            let Some(window) = windows.next_window()? else {
                break;
            };
            let retained = self.finish(&mut transcript, window)?;
            transcript.publish(windows, self.ctl, retained)?;
        }
        self.ctl.check_abort()?;
        Ok(transcript.words)
    }

    fn finish(
        &mut self,
        transcript: &mut WindowTranscript,
        window: PcmWindow<'_>,
    ) -> Result<usize, GigasttError> {
        self.ctl.check_abort()?;
        let span = window.start_sample..window.start_sample + window.samples.len();
        let decoded = self
            .worker()
            .decode(window, self.triplet, self.ctl.file_zero_context)?;
        Ok(transcript.stitch(span, decoded.words, self.ctl))
    }
}

impl<'a> WordDecoder<'a> {
    fn worker(&self) -> WindowWorker<'a> {
        WindowWorker {
            engine: self.engine,
            biaser: self.biaser,
            abort: self.ctl.abort,
        }
    }
}

pub(super) fn remap(words: &mut [WordInfo], regions: &[(usize, usize)]) {
    for word in words {
        word.start = crate::vad::remap_compressed_seconds(word.start, regions, 16000.0);
        word.end = crate::vad::remap_compressed_seconds(word.end, regions, 16000.0);
    }
}

/// Only thread-safe inputs cross the worker boundary. Publication stays
/// on the requesting thread, even if several windows run concurrently.
#[derive(Clone, Copy)]
struct WindowWorker<'a> {
    engine: &'a Engine,
    biaser: Option<&'a bias::Biaser>,
    abort: Option<&'a (dyn Fn() -> bool + Sync)>,
}

struct WindowDecode {
    words: Vec<WordInfo>,
    completed: bool,
}

impl WindowWorker<'_> {
    fn decode(
        self,
        window: PcmWindow<'_>,
        triplet: &mut SessionTriplet,
        zero_context: bool,
    ) -> Result<WindowDecode, GigasttError> {
        // Window starts are aligned to encoder frames by the PCM source.
        let frame_offset = window.start_sample / (HOP_LENGTH * ENCODER_SUBSAMPLING);
        decode_file_zero_context(window.samples, zero_context, self.abort, |input, limit| {
            let (features, num_frames) = self.engine.features.compute(input);
            let mut decoder_state = DecoderState::new(self.engine.tokenizer.blank_id());
            self.engine
                .run_inference(
                    triplet,
                    &mut decoder_state,
                    InferenceWindow {
                        features: &features,
                        num_frames,
                        frame_offset,
                        biaser: self.biaser,
                        abort: self.abort,
                        token_frame_limit: limit,
                        ..Default::default()
                    },
                )
                .map(|r| WindowDecode {
                    words: r.0,
                    completed: !self.abort.is_some_and(|abort| abort()),
                })
        })
    }
}

/// Decode one physical window. Only the explicitly opted-in, full-size native
/// window is extended. A synthetic-tail label invalidates the entire padded
/// result; retry exactly once with the original PCM and a fresh decoder.
fn decode_file_zero_context<T>(
    physical: &[f32],
    enabled: bool,
    abort: Option<&(dyn Fn() -> bool + Sync)>,
    mut decode: impl FnMut(&[f32], Option<usize>) -> anyhow::Result<T>,
) -> Result<T, GigasttError> {
    let inference_error = |e: anyhow::Error| GigasttError::Inference { source: e.into() };
    if !enabled || physical.len() != crate::inference::windows::CHUNK_WINDOW_SAMPLES_ORT {
        return decode(physical, None).map_err(inference_error);
    }
    let ctl = DecodeControls {
        abort,
        ..Default::default()
    };
    ctl.check_abort()?;
    const ZERO_CONTEXT_SAMPLES: usize = 32_000;
    let mut padded = Vec::with_capacity(physical.len() + ZERO_CONTEXT_SAMPLES);
    padded.extend_from_slice(physical);
    padded.resize(physical.len() + ZERO_CONTEXT_SAMPLES, 0.0);
    let physical_frames = physical.len() / (HOP_LENGTH * ENCODER_SUBSAMPLING);
    let candidate = decode(&padded, Some(physical_frames));
    ctl.check_abort()?;
    match candidate {
        Ok(decoded) => Ok(decoded),
        Err(error) if error.is::<super::infer::SyntheticTailToken>() => {
            tracing::warn!(
                %error,
                "file zero context rejected synthetic-tail token; decoding original window once"
            );
            drop(padded);
            ctl.check_abort()?;
            let fallback = decode(physical, None);
            ctl.check_abort()?;
            fallback.map_err(inference_error)
        }
        Err(error) => Err(inference_error(error)),
    }
}
