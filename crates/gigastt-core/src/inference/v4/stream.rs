//! Session-owned, native cached v4 RNNT and CTC streaming. No legacy window cursor.

mod acoustic;
mod decoder;
mod model_loading;
mod packet;
mod publication;
mod slots;

use acoustic::AcousticCache;
#[cfg(test)]
mod trace_tests;
#[cfg(all(test, not(miri)))]
use super::engine::decode::Prediction;
#[cfg(test)]
use super::engine::decode::Trace;
#[cfg(all(test, not(miri)))]
use acoustic::{acoustic_outputs, scalar, take_mel};
use decoder::*;
use packet::{Packet, State, StreamProfile};
#[cfg(test)]
use trace_tests::PacketTrace;

use anyhow::{Context, Result as AnyResult, ensure};
use parking_lot::Mutex;
use std::path::Path;
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

use super::{
    LanguageHint, SAMPLE_RATE, V4Frontend, V4Token, V4Tokenizer, complete_mel_frames,
    encoder::{CHANNELS, Encoded, MULTILINGUAL_CHANNELS},
    engine::{Head, acquire_request_slot, decode::GreedyState, inference_error, model_error},
    group_word_spans_at,
    session::{check_cancel, f32_output, f32_tensor, i64_tensor, run_session},
};
use crate::{
    error::GigasttError,
    inference::{
        HOP_LENGTH as HOP, N_FFT as WINDOW, N_MELS as MELS, SECONDS_PER_FRAME as FRAME_SECONDS,
    },
    model::{
        CtcStreamingArtifactRole as CtcRole, MULTILINGUAL_STREAMING_FRONT_CACHE_SHAPES,
        MULTILINGUAL_STREAMING_LAYER_CACHE_SHAPES, PackHead, QualifiedMultilingualStreamingPack,
        QualifiedV4CtcStreamingPack, QualifiedV4StreamingPack, StreamingArtifactRole as Role,
        TranscriptStyle, V4_STREAMING_FRONT_CACHE_SHAPES, V4_STREAMING_LAYER_CACHE_SHAPES,
        V4_STREAMING_LEFT_CONTEXT_FRAMES, V4StreamContext,
    },
    runtime::{
        RuntimeSession, Tensor, TensorData,
        ort::v4::{
            load_multilingual_streaming_cpu, load_verified_ctc_streaming_cpu,
            load_verified_streaming_cpu,
        },
    },
    transcript::{ConfidenceAccumulator, WordInfo},
};

/// Native streaming accepts at most one second of canonical PCM per call.
pub const V4_STREAM_MAX_PACKET_SAMPLES: usize = SAMPLE_RATE;
/// Maximum total canonical samples in a session, including its final packet.
pub const V4_STREAM_MAX_SESSION_SAMPLES: usize = 3600 * SAMPLE_RATE;
/// Maximum concurrently owned stream states per loaded engine. Inference
/// calls share one execution slot; the states themselves never share caches.
pub const V4_STREAM_MAX_SESSIONS: usize = 2;

/// Select either independent transcript head, or both sharing the acoustic steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum V4StreamingStyles {
    /// Unformatted raw head.
    Raw,
    /// Formatted end-to-end head.
    E2e,
    /// Both distinct heads, sharing the acoustic computation.
    Both,
}
impl V4StreamingStyles {
    fn raw(self) -> bool {
        matches!(self, Self::Raw | Self::Both)
    }
    fn e2e(self) -> bool {
        matches!(self, Self::E2e | Self::Both)
    }
}
impl From<TranscriptStyle> for V4StreamingStyles {
    fn from(style: TranscriptStyle) -> Self {
        match style {
            TranscriptStyle::Raw => Self::Raw,
            TranscriptStyle::E2e => Self::E2e,
        }
    }
}

/// New output of a selected head. Newly emitted raw tokens may precede text
/// and word publication (which waits for a completed lexical boundary).
#[derive(Debug, Clone)]
pub struct V4StreamingDelta {
    /// Newly committed literal decoded text, without any extra normalization.
    pub text: String,
    /// New literal word groups on the absolute 40ms grid, with derived confidence.
    pub words: Vec<WordInfo>,
    /// Newly emitted nonblank IDs and absolute frame offsets, even if their
    /// lexical word is not yet publishable. These tokens are never replayed.
    pub tokens: Vec<V4Token>,
    #[cfg(test)]
    trace: Trace,
    #[cfg(test)]
    ctc_log_probs: Vec<f32>,
    #[cfg(test)]
    ctc_labels: Vec<usize>,
}
impl V4StreamingDelta {
    fn empty() -> Self {
        Self {
            text: String::new(),
            words: Vec::new(),
            tokens: Vec::new(),
            #[cfg(test)]
            trace: Trace::default(),
            #[cfg(test)]
            ctc_log_probs: Vec::new(),
            #[cfg(test)]
            ctc_labels: Vec::new(),
        }
    }
}

/// One atomic native streaming packet result. An error returns no head delta.
#[derive(Debug)]
pub struct V4StreamingPacket {
    /// Raw output, absent unless explicitly selected.
    pub raw: Option<V4StreamingDelta>,
    /// Formatted output, absent unless explicitly selected.
    pub e2e: Option<V4StreamingDelta>,
    /// Total number of accepted canonical samples in this stream.
    pub samples: usize,
    /// Absolute number of valid encoder frames already decoded.
    pub encoded_frames: usize,
    /// True after explicit final packet/flush (including finished no-ops).
    pub finished: bool,
    #[cfg(test)]
    trace: PacketTrace,
}

// Test doubles exercise the same state and slot ownership without loading MKL
// or models. The concrete production closure is a verified V4Frontend.
type MelComputer = dyn Fn(&[f32]) -> AnyResult<Vec<f32>> + Send + Sync;

/// Loaded verified cached-streaming FP32 CPU graph group. This is distinct
/// from the full-context V4Engine and the legacy streaming engine.
pub struct V4StreamingEngine {
    mel: Box<MelComputer>,
    front: Box<dyn RuntimeSession>,
    step: Box<dyn RuntimeSession>,
    raw: StreamHead,
    e2e: StreamHead,
    request: Mutex<()>,
    active: AtomicUsize,
    pack_identity: String,
    profile: StreamProfile,
}
impl V4StreamingEngine {
    /// Recognition architecture of this loaded streaming graph group.
    pub fn head(&self) -> PackHead {
        self.profile.head()
    }
    /// Content identity of the pinned graph group and metadata.
    pub fn pack_identity(&self) -> &str {
        &self.pack_identity
    }
    /// Reserve ownership of one independent state. No graph call is made.
    /// Drop the session to release its reservation (including failed/finished states).
    pub fn start_session(
        self: &Arc<Self>,
        context: V4StreamContext,
        styles: V4StreamingStyles,
    ) -> Result<V4StreamingSession, GigasttError> {
        self.start_internal(context, styles, None)
    }
    fn start_internal(
        self: &Arc<Self>,
        context: V4StreamContext,
        styles: V4StreamingStyles,
        conditioning: Option<(LanguageHint, WordStartAttribution)>,
    ) -> Result<V4StreamingSession, GigasttError> {
        if (self.profile == StreamProfile::Multilingual) != conditioning.is_some() {
            return Err(GigasttError::InvalidInput {
                message: "streaming model family and conditioning disagree".into(),
            });
        }
        let (hint, raw_word_start) = match conditioning {
            Some((hint, timing)) => (Some(hint), timing),
            None => (None, WordStartAttribution::AuthorAlignment),
        };
        slots::reserve(&self.active)?;
        let mut session = V4StreamingSession {
            engine: self.clone(),
            context,
            styles,
            state: None,
            hint,
            raw_word_start,
        };
        // On failure Drop rolls back the reserved owner slot.
        session.reset(context)?;
        Ok(session)
    }
}

/// One session owns both the acoustic caches and selected head histories.
/// A preflight/checkout error leaves the state untouched. An error after
/// entering packet processing discards the live state and requires reset;
/// no partial packet result can escape. Native calls cannot be preempted.
pub struct V4StreamingSession {
    engine: Arc<V4StreamingEngine>,
    context: V4StreamContext,
    styles: V4StreamingStyles,
    state: Option<State>,
    hint: Option<LanguageHint>,
    raw_word_start: WordStartAttribution,
}
impl Drop for V4StreamingSession {
    fn drop(&mut self) {
        // Release state memory before admitting a replacement session.
        self.state = None;
        self.engine.active.fetch_sub(1, Ordering::AcqRel);
    }
}
impl V4StreamingSession {
    /// The explicit currently configured context.
    pub fn context(&self) -> V4StreamContext {
        self.context
    }
    /// The fixed head selection for this session.
    pub fn styles(&self) -> V4StreamingStyles {
        self.styles
    }
    /// Discard all PCM/mel, cache and head history; context is explicit.
    pub fn reset(&mut self, context: V4StreamContext) -> Result<(), GigasttError> {
        self.state = None;
        self.context = context;
        self.state = Some(State::new(
            self.styles,
            self.engine.profile,
            self.raw_word_start,
        )?);
        Ok(())
    }
    /// Submit one canonical finite 16 kHz mono f32 packet. No hidden padding,
    /// resampling or splitting occurs. EOF pads only pending complete mel
    /// frames to the context block, not PCM. Finished sessions ignore all
    /// later input until explicit reset (including repeated flush).
    pub fn push_pcm(
        &mut self,
        pcm: &[f32],
        final_packet: bool,
        cancel: Option<&AtomicBool>,
    ) -> Result<V4StreamingPacket, GigasttError> {
        let state = self
            .state
            .as_mut()
            .ok_or_else(|| GigasttError::InvalidInput {
                message: "v4 streaming session failed; reset required".into(),
            })?;
        if state.finished {
            return Ok(state.empty_packet());
        }
        check_cancel(cancel)?;
        let samples = state.samples_after(pcm)?;
        let slot = acquire_request_slot(&self.engine.request, cancel)?;
        let packet = Packet {
            context: self.context,
            hint: self.hint,
            samples,
            final_packet,
            cancel,
            #[cfg(test)]
            trace: PacketTrace::default(),
        };
        let result = state.process(&self.engine, pcm, packet);
        if result.is_err() {
            self.state = None;
        }
        drop(slot);
        result
    }
    /// Explicit EOF without inventing audio samples.
    pub fn flush(
        &mut self,
        cancel: Option<&AtomicBool>,
    ) -> Result<V4StreamingPacket, GigasttError> {
        self.push_pcm(&[], true, cancel)
    }
}

/// Loaded independently verified language-conditioned FP32 cached-streaming pack.
pub struct MultilingualV2StreamingEngine {
    shared: Arc<V4StreamingEngine>,
}
impl MultilingualV2StreamingEngine {
    /// Family/mode-specific byte identity of the loaded pack.
    pub fn pack_identity(&self) -> &str {
        self.shared.pack_identity()
    }
    /// Reserve one independent session with explicit language conditioning (not detection).
    pub fn start_session(
        &self,
        context: V4StreamContext,
        styles: V4StreamingStyles,
        hint: LanguageHint,
    ) -> Result<MultilingualV2StreamingSession, GigasttError> {
        Ok(MultilingualV2StreamingSession {
            inner: self.shared.start_internal(
                context,
                styles,
                Some((hint, WordStartAttribution::MultilingualRawLexical)),
            )?,
            hint,
        })
    }
}
/// Independent conditioned acoustic/recurrent stream; a hint change resets all history.
pub struct MultilingualV2StreamingSession {
    inner: V4StreamingSession,
    hint: LanguageHint,
}
impl MultilingualV2StreamingSession {
    /// Confidence for the committed raw words, weighted by their original
    /// token evidence spans before lexical onset projection.
    pub fn raw_evidence_confidence(&self) -> Option<f32> {
        self.inner
            .state
            .as_ref()?
            .raw
            .as_ref()?
            .evidence_confidence
            .as_ref()?
            .mean()
    }

    /// Active conditioning hint, not a detected language.
    pub fn language_hint(&self) -> LanguageHint {
        self.hint
    }
    /// Active streaming context.
    pub fn context(&self) -> V4StreamContext {
        self.inner.context()
    }
    /// Fixed raw/e2e head selection.
    pub fn styles(&self) -> V4StreamingStyles {
        self.inner.styles()
    }
    /// Discard every PCM/mel/cache/head history and explicitly set context and hint.
    pub fn reset(
        &mut self,
        context: V4StreamContext,
        hint: LanguageHint,
    ) -> Result<(), GigasttError> {
        self.hint = hint;
        self.inner.hint = Some(hint);
        self.inner.reset(context)
    }
    /// Changing the hint is a full reset, including after EOF; no prior transcript is replayed.
    pub fn set_language(&mut self, hint: LanguageHint) -> Result<(), GigasttError> {
        self.reset(self.context(), hint)
    }
    /// Submit bounded finite canonical mono 16kHz PCM, with the same lifecycle as native v4.
    pub fn push_pcm(
        &mut self,
        pcm: &[f32],
        final_packet: bool,
        cancel: Option<&AtomicBool>,
    ) -> Result<V4StreamingPacket, GigasttError> {
        self.inner.push_pcm(pcm, final_packet, cancel)
    }
    /// Flush the remaining complete Mel frames without inventing source PCM.
    pub fn flush(
        &mut self,
        cancel: Option<&AtomicBool>,
    ) -> Result<V4StreamingPacket, GigasttError> {
        self.inner.flush(cancel)
    }
}

#[cfg(all(test, not(miri)))]
#[path = "stream/tests/oracle/mod.rs"]
mod oracle;
#[cfg(all(test, not(miri)))]
mod tests;
