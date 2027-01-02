//! Mono file and upload decoding with one routing and fallback policy.
#![cfg(feature = "file-decode")]
use super::transcribe::FileRequest;
use super::*;
use std::time::Instant;

pub(super) enum Recording<'a> {
    Path(&'a str),
    Bytes(bytes::Bytes),
}

impl Recording<'_> {
    fn windows(
        &self,
        spec: WindowSpec,
        limit: Option<f64>,
    ) -> Result<audio::FileWindows, GigasttError> {
        match self {
            Self::Path(path) => audio::FileWindows::open(path, spec, limit),
            Self::Bytes(data) => audio::FileWindows::from_bytes(data.clone(), spec, limit),
        }
        .map_err(audio::decode_error)
    }
    fn samples(
        self,
        limit: Option<f64>,
        ctl: DecodeControls<'_>,
    ) -> Result<Vec<f32>, GigasttError> {
        match self {
            Self::Path(path) => audio::decode_audio_file_with_abort(path, limit, ctl.abort),
            Self::Bytes(data) => audio::decode_audio_bytes_with_abort(data, limit, ctl.abort),
        }
        .map_err(audio::decode_error)
    }
}

impl Engine {
    /// Offline diarization needs the whole recording for a second pass.
    pub(crate) fn stream_eligible(&self, diarize: bool) -> bool {
        !(cfg!(feature = "diarization-runtime") && diarize)
    }

    pub(super) fn transcribe_recording(
        &self,
        source: Recording<'_>,
        triplet: &mut SessionTriplet,
        request: FileRequest<'_>,
    ) -> Result<TranscribeResult, GigasttError> {
        let options = request.options;
        let limit = request.max_audio_secs;
        if !self.stream_eligible(request.diarize) {
            let samples = source.samples(limit, options.ctl)?;
            return self.transcribe_samples_with_overrides(&samples, triplet, request);
        }
        options.ctl.check_abort()?;
        if let Some(result) = self.transcribe_vad_file(&source, triplet, &request)? {
            return Ok(result);
        }
        options.ctl.check_abort()?;
        let spec = window_spec(self.ane_encoder, self.variant.is_ctc());
        let mut windows = source.windows(spec, limit)?;
        let start = Instant::now();
        let words = self.file_words(&mut windows, triplet, options)?;
        let duration_s = windows.total_16k_samples() as f64 / 16000.0;
        let result = self.finish_transcribe_result(words, duration_s, options)?;
        log_completion(start, duration_s, None);
        Ok(result)
    }

    fn file_words(
        &self,
        windows: &mut dyn PcmWindows,
        triplet: &mut SessionTriplet,
        options: DecodeOptions<'_>,
    ) -> Result<Vec<WordInfo>, GigasttError> {
        let bias = options
            .hotwords
            .and_then(|hw| self.build_request_biaser(hw));
        self.word_decoder(
            triplet,
            self.select_biaser(options.hotwords, &bias),
            options.ctl,
        )
        .windows(windows)
    }

    fn transcribe_vad_file(
        &self,
        source: &Recording<'_>,
        triplet: &mut SessionTriplet,
        request: &FileRequest<'_>,
    ) -> Result<Option<TranscribeResult>, GigasttError> {
        let Some(vad) = self
            .vad
            .as_ref()
            .filter(|_| request.options.overrides.vad.unwrap_or(true))
        else {
            return Ok(None);
        };
        let start = Instant::now();
        let DecodeOptions { hotwords, ctl, .. } = request.options;
        let bias = hotwords.and_then(|hw| self.build_request_biaser(hw));
        let biaser = self.select_biaser(hotwords, &bias);
        let mut windows = audio::VadWindows::new(
            source.windows(audio::VadWindows::pull_spec(), request.max_audio_secs)?,
            vad,
            &self.vad_config,
            window_spec(self.ane_encoder, self.variant.is_ctc()),
        )
        .with_abort(ctl.abort.map(|a| a as &dyn Fn() -> bool));
        let mut words = self
            .word_decoder(triplet, biaser, ctl)
            .windows(&mut windows)?;
        ctl.check_abort()?;
        if windows.needs_fallback() {
            // Re-open the source from the beginning after silence or a failed scan.
            tracing::warn!("VAD produced no usable speech regions; decoding full audio");
            return Ok(None);
        }
        let regions = windows.regions();
        words::remap(&mut words, regions);
        let duration_s = windows.total_16k_samples() as f64 / 16000.0;
        log_completion(start, duration_s, Some(regions.len()));
        self.finish_transcribe_result(words, duration_s, request.options)
            .map(Some)
    }
}

fn log_completion(start: Instant, duration_s: f64, regions: Option<usize>) {
    let wall_s = start.elapsed().as_secs_f64();
    let rtf = if duration_s > 0.0 {
        wall_s / duration_s
    } else {
        0.0
    };
    if let Some(regions) = regions {
        tracing::info!(
            audio_s = format_args!("{duration_s:.2}"),
            wall_s = format_args!("{wall_s:.2}"),
            rtf = format_args!("{rtf:.3}"),
            regions,
            "transcribe complete (streaming windows, vad)"
        );
    } else {
        tracing::info!(
            audio_s = format_args!("{duration_s:.2}"),
            wall_s = format_args!("{wall_s:.2}"),
            rtf = format_args!("{rtf:.3}"),
            "transcribe complete (streaming windows)"
        );
    }
}
