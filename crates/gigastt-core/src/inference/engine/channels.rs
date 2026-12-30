//! Stereo / `channels=split` transcription.

use super::*;

impl Engine {
    /// Transcribe a multi-channel recording with one speaker label per channel.
    ///
    /// Runs the engine once per channel sequentially on the supplied triplet. The
    /// caller is responsible for deciding whether to use this mode (e.g. after
    /// checking for dual-mono). Channel 0 becomes `speaker_0`, channel 1
    /// `speaker_1`, and so on. Results are merged into a single chronologically
    /// ordered transcript.
    ///
    /// Per-channel `text` fields are ignored: the merged transcript's text is
    /// rebuilt from the merged words after the final ITN/punctuation pass.
    ///
    /// Thin wrapper over [`Engine::transcribe_request`] with default overrides
    /// and no hotwords.
    #[cfg(feature = "file-decode")]
    pub fn transcribe_channels(
        &self,
        channels: &[Vec<f32>],
        triplet: &mut SessionTriplet,
    ) -> Result<TranscribeResult, GigasttError> {
        self.transcribe_request(
            TranscribeRequest::new(TranscribeSource::Channels(channels)),
            triplet,
        )
    }

    pub(super) fn transcribe_channels_inner(
        &self,
        channels: &[Vec<f32>],
        triplet: &mut SessionTriplet,
        options: DecodeOptions<'_>,
    ) -> Result<TranscribeResult, GigasttError> {
        if channels.is_empty() {
            return Ok(TranscribeResult {
                text: String::new(),
                words: Vec::new(),
                duration_s: 0.0,
                confidence: None,
            });
        }
        self.merge_channels(channels.len(), options, |index, ctl| {
            let samples = &channels[index];
            let words =
                self.decode_words_for_samples(samples, triplet, DecodeOptions { ctl, ..options })?;
            completed_channel(words, samples.len(), ctl)
        })
    }

    /// Pull one channel at a time to bound decoded audio memory to one window.
    #[cfg(feature = "file-decode")]
    pub(super) fn transcribe_channel_streams(
        &self,
        file: ChannelFile,
        triplet: &mut SessionTriplet,
        options: DecodeOptions<'_>,
    ) -> Result<TranscribeResult, GigasttError> {
        let request_biaser = options
            .hotwords
            .and_then(|hw| self.build_request_biaser(hw));
        let biaser = self.select_biaser(options.hotwords, &request_biaser);
        let spec = window_spec(self.ane_encoder, self.variant.is_ctc());
        self.merge_channels(file.channels, options, |index, ctl| {
            let mut windows =
                audio::FileWindows::from_bytes_channel(file.data.clone(), spec, file.limit, index)
                    .map_err(audio::decode_error)?;
            let words = self
                .word_decoder(triplet, biaser, ctl)
                .windows(&mut windows)?;
            completed_channel(words, windows.total_16k_samples(), ctl)
        })
    }

    /// Each channel publishes its own words but progress uses one cumulative clock.
    fn merge_channels(
        &self,
        count: usize,
        options: DecodeOptions<'_>,
        mut decode: impl FnMut(
            usize,
            DecodeControls<'_>,
        ) -> Result<(Vec<WordInfo>, usize), GigasttError>,
    ) -> Result<TranscribeResult, GigasttError> {
        let ctl = options.ctl;
        let mut results = Vec::with_capacity(count);
        let mut completed = 0u64;
        for channel in 0..count {
            let publish = |update: WordUpdate| {
                ctl.publish_update(WordUpdate {
                    channel: Some(channel),
                    ..update
                })
            };
            let report = |n| ctl.report(completed.saturating_add(n));
            let local = DecodeControls {
                on_progress: ctl.on_progress.map(|_| &report as &dyn Fn(u64)),
                on_partial: ctl.on_partial.map(|_| &publish as PartialSink),
                ..ctl
            };
            let (words, len) = decode(channel, local)?;
            completed = completed.saturating_add(len as u64);
            results.push(TranscribeResult {
                confidence: aggregate_confidence(&words),
                text: String::new(),
                words,
                duration_s: len as f64 / 16000.0,
            });
        }
        let merged = merge_channel_results(results);
        self.finish_transcribe_result(merged.words, merged.duration_s, options)
    }
}

#[cfg(feature = "file-decode")]
pub(super) struct ChannelFile {
    pub(super) data: bytes::Bytes,
    pub(super) channels: usize,
    pub(super) limit: Option<f64>,
}

// Publish completion while the current channel's source is still alive.
// The local progress callback adds the lengths of the preceding channels.
fn completed_channel(
    words: Vec<WordInfo>,
    samples: usize,
    ctl: DecodeControls<'_>,
) -> Result<(Vec<WordInfo>, usize), GigasttError> {
    ctl.check_abort()?;
    ctl.report(samples as u64);
    Ok((words, samples))
}
