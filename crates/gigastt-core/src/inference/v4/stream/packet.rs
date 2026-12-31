//! Session lifecycle and atomic packet processing.
use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StreamProfile {
    V4,
    Ctc,
    Multilingual,
}
impl StreamProfile {
    pub(super) const fn head(self) -> PackHead {
        match self {
            Self::Ctc => PackHead::Ctc,
            _ => PackHead::Rnnt,
        }
    }
    pub(super) const fn channels(self) -> usize {
        match self {
            Self::V4 | Self::Ctc => CHANNELS,
            Self::Multilingual => MULTILINGUAL_CHANNELS,
        }
    }
    pub(super) const fn front(self) -> &'static [&'static [usize]] {
        match self {
            Self::V4 | Self::Ctc => V4_STREAMING_FRONT_CACHE_SHAPES,
            Self::Multilingual => MULTILINGUAL_STREAMING_FRONT_CACHE_SHAPES,
        }
    }
    pub(super) const fn layers(self) -> &'static [&'static [usize]] {
        match self {
            Self::V4 | Self::Ctc => V4_STREAMING_LAYER_CACHE_SHAPES,
            Self::Multilingual => MULTILINGUAL_STREAMING_LAYER_CACHE_SHAPES,
        }
    }
    pub(super) const fn blank(self, style: TranscriptStyle) -> usize {
        match self {
            Self::V4 => crate::model::V4_RNNT_SPLIT_ABI.blank_id,
            Self::Ctc => crate::model::ctc_classes(style) - 1,
            Self::Multilingual => crate::model::multilingual_v2_abi(style).blank_id,
        }
    }
}

pub(super) struct Packet<'a> {
    pub(super) context: V4StreamContext,
    pub(super) hint: Option<LanguageHint>,
    pub(super) samples: usize,
    pub(super) final_packet: bool,
    pub(super) cancel: Option<&'a AtomicBool>,
    #[cfg(test)]
    pub(super) trace: PacketTrace,
}

pub(super) struct State {
    pub(super) samples: usize,
    pub(super) finished: bool,
    pub(super) acoustic: AcousticCache,
    pub(super) raw: Option<HeadState>,
    pub(super) e2e: Option<HeadState>,
}
impl State {
    pub(super) fn new(
        styles: V4StreamingStyles,
        profile: StreamProfile,
        raw_word_start: WordStartAttribution,
    ) -> Result<Self, GigasttError> {
        Ok(Self {
            samples: 0,
            finished: false,
            acoustic: AcousticCache::new(profile)?,
            raw: styles
                .raw()
                .then(|| HeadState::new(profile, TranscriptStyle::Raw, raw_word_start)),
            e2e: styles.e2e().then(|| {
                HeadState::new(
                    profile,
                    TranscriptStyle::E2e,
                    WordStartAttribution::AuthorAlignment,
                )
            }),
        })
    }
    pub(super) fn samples_after(&self, pcm: &[f32]) -> Result<usize, GigasttError> {
        if pcm.len() > V4_STREAM_MAX_PACKET_SAMPLES || pcm.iter().any(|x| !x.is_finite()) {
            return Err(GigasttError::InvalidAudio {
                reason: "v4 streaming packet must be finite mono 16 kHz PCM, at most 16000 samples"
                    .into(),
            });
        }
        self.samples
            .checked_add(pcm.len())
            .filter(|&n| n <= V4_STREAM_MAX_SESSION_SAMPLES)
            .ok_or_else(|| GigasttError::AudioTooLong {
                observed_secs: (self.samples as f64 + pcm.len() as f64) / SAMPLE_RATE as f64,
                limit_secs: V4_STREAM_MAX_SESSION_SAMPLES as f64 / SAMPLE_RATE as f64,
            })
    }

    pub(super) fn empty_packet(&self) -> V4StreamingPacket {
        V4StreamingPacket {
            raw: self.raw.as_ref().map(|_| V4StreamingDelta::empty()),
            e2e: self.e2e.as_ref().map(|_| V4StreamingDelta::empty()),
            samples: self.samples,
            encoded_frames: self.acoustic.position,
            finished: self.finished,
            #[cfg(test)]
            trace: PacketTrace::default(),
        }
    }

    pub(super) fn process(
        &mut self,
        engine: &V4StreamingEngine,
        pcm: &[f32],
        mut packet: Packet<'_>,
    ) -> Result<V4StreamingPacket, GigasttError> {
        let encoded = self.acoustic.encode(engine, &mut packet, pcm)?;
        let block = Block {
            encoded: encoded.as_ref(),
            profile: engine.profile,
            final_samples: packet.final_packet.then_some(packet.samples),
            cancel: packet.cancel,
        };
        // Keep the reference head order. Only publish after both heads succeed.
        let advance = |state: &mut Option<HeadState>, head: &StreamHead, style| {
            state
                .as_mut()
                .map(|s| s.advance(head, style, &block))
                .transpose()
        };
        let e2e = advance(&mut self.e2e, &engine.e2e, TranscriptStyle::E2e)?;
        let raw = advance(&mut self.raw, &engine.raw, TranscriptStyle::Raw)?;
        decode::check_cancel(packet.cancel)?;
        self.samples = packet.samples;
        self.finished = packet.final_packet;
        Ok(V4StreamingPacket {
            raw,
            e2e,
            samples: self.samples,
            encoded_frames: self.acoustic.position,
            finished: self.finished,
            #[cfg(test)]
            trace: packet.trace,
        })
    }
}
