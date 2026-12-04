//! Session-owned, native cached v4 RNNT and CTC streaming. No legacy window cursor.

use anyhow::{Context, Result as AnyResult, ensure};
use parking_lot::Mutex;
use std::path::Path;
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

use super::{
    LanguageHint, V4Frontend, V4Token, V4Tokenizer,
    engine::{
        acquire_request_slot,
        decode::{self, Encoded, GreedyState, f32_output, f32_tensor, i64_tensor, run_session},
        inference_error, model_error,
    },
    group_word_spans_at,
};
use crate::{
    error::GigasttError,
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

const MELS: usize = 64;
const CHANNELS: usize = 768;
const WINDOW: usize = 320;
const HOP: usize = 160;
const SAMPLE_RATE: usize = 16_000;
const FRAME_SECONDS: f64 = 0.04;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamProfile {
    V4,
    Ctc,
    Multilingual,
}
impl StreamProfile {
    const fn head(self) -> PackHead {
        match self {
            Self::Ctc => PackHead::Ctc,
            _ => PackHead::Rnnt,
        }
    }
    const fn channels(self) -> usize {
        match self {
            Self::V4 | Self::Ctc => CHANNELS,
            Self::Multilingual => 1024,
        }
    }
    const fn front(self) -> &'static [&'static [usize]] {
        match self {
            Self::V4 | Self::Ctc => V4_STREAMING_FRONT_CACHE_SHAPES,
            Self::Multilingual => MULTILINGUAL_STREAMING_FRONT_CACHE_SHAPES,
        }
    }
    const fn layers(self) -> &'static [&'static [usize]] {
        match self {
            Self::V4 | Self::Ctc => V4_STREAMING_LAYER_CACHE_SHAPES,
            Self::Multilingual => MULTILINGUAL_STREAMING_LAYER_CACHE_SHAPES,
        }
    }
    const fn blank(self, style: TranscriptStyle) -> usize {
        match (self, style) {
            (Self::V4, _) => 1024,
            (Self::Ctc, style) => crate::model::ctc_classes(style) - 1,
            (Self::Multilingual, TranscriptStyle::Raw) => 2026,
            (Self::Multilingual, TranscriptStyle::E2e) => 4026,
        }
    }
}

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
    trace: decode::Trace,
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
            trace: decode::Trace::default(),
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

struct Head {
    tokenizer: V4Tokenizer,
    predictor: Box<dyn RuntimeSession>,
    joiner: Box<dyn RuntimeSession>,
}
impl Head {
    fn load_multilingual(
        pack: &QualifiedMultilingualStreamingPack,
        style: TranscriptStyle,
    ) -> AnyResult<Self> {
        let (predictor, joiner) = match style {
            TranscriptStyle::Raw => (Role::RawDecoder, Role::RawJoint),
            TranscriptStyle::E2e => (Role::E2eDecoder, Role::E2eJoint),
        };
        Ok(Self {
            tokenizer: V4Tokenizer::from_multilingual_streaming_pack(pack, style)?,
            predictor: load_multilingual_streaming_cpu(pack.read_graph_bytes(predictor)?)?,
            joiner: load_multilingual_streaming_cpu(pack.read_graph_bytes(joiner)?)?,
        })
    }
    fn load(pack: &QualifiedV4StreamingPack, style: TranscriptStyle) -> AnyResult<Self> {
        let (predictor, joiner) = match style {
            TranscriptStyle::Raw => (Role::RawDecoder, Role::RawJoint),
            TranscriptStyle::E2e => (Role::E2eDecoder, Role::E2eJoint),
        };
        Ok(Self {
            tokenizer: V4Tokenizer::from_bytes(style, &pack.read_tokenizer_bytes(style)?)?,
            predictor: load_verified_streaming_cpu(pack.read_graph_bytes(predictor)?)?,
            joiner: load_verified_streaming_cpu(pack.read_graph_bytes(joiner)?)?,
        })
    }
}

struct CtcHead {
    vocabulary: Vec<String>,
    scorer: Box<dyn RuntimeSession>,
}
impl CtcHead {
    fn load(pack: &QualifiedV4CtcStreamingPack, style: TranscriptStyle) -> AnyResult<Self> {
        let role = match style {
            TranscriptStyle::Raw => CtcRole::RawCtc,
            TranscriptStyle::E2e => CtcRole::E2eCtc,
        };
        Ok(Self {
            vocabulary: pack
                .vocabulary(style)?
                .into_iter()
                .map(|c| c.to_string())
                .collect(),
            scorer: load_verified_ctc_streaming_cpu(pack.read_graph(role)?)?,
        })
    }
}
enum StreamHead {
    Rnnt(Box<Head>),
    Ctc(CtcHead),
}
impl StreamHead {
    fn piece(&self, id: usize) -> AnyResult<&str> {
        match self {
            Self::Rnnt(head) => head.tokenizer.id_to_piece(id),
            Self::Ctc(head) => head
                .vocabulary
                .get(id)
                .map(String::as_str)
                .context("invalid CTC token ID"),
        }
    }
    fn text(&self, ids: &[usize]) -> AnyResult<String> {
        match self {
            Self::Rnnt(head) => head.tokenizer.decode(ids),
            Self::Ctc(_) => ids.iter().map(|id| self.piece(*id)).collect(),
        }
    }
}
#[derive(Default)]
struct CtcState {
    previous: Option<usize>,
    frame_offset: usize,
}
impl CtcState {
    fn collapse(
        &mut self,
        scores: &[f32],
        classes: usize,
        delta: &mut V4StreamingDelta,
    ) -> AnyResult<()> {
        ensure!(
            classes > 1 && scores.len().is_multiple_of(classes),
            "invalid CTC logit geometry"
        );
        let blank = classes - 1;
        for (local, row) in scores.chunks_exact(classes).enumerate() {
            let id = decode::argmax_first(row);
            #[cfg(test)]
            delta.ctc_labels.push(id);
            if id != blank && self.previous != Some(id) {
                ensure!(
                    row[id] <= 0.0 && row[id].is_finite(),
                    "invalid CTC selected log probability"
                );
                delta.tokens.push(V4Token {
                    id,
                    frame: self.frame_offset + local,
                    confidence: f64::from(row[id]).exp(),
                });
            }
            self.previous = Some(id);
        }
        self.frame_offset += scores.len() / classes;
        Ok(())
    }
    fn advance(
        &mut self,
        head: &CtcHead,
        encoded: &Encoded,
        delta: &mut V4StreamingDelta,
        cancel: Option<&AtomicBool>,
    ) -> Result<(), GigasttError> {
        let input = f32_tensor(&[1, CHANNELS, encoded.valid], encoded.data.clone())?;
        let outputs = run_session(head.scorer.as_ref(), &[input], cancel)?;
        let [scores]: [Tensor; 1] = outputs.try_into().map_err(|_| {
            inference_error(anyhow::anyhow!("expected one streaming CTC score tensor"))
        })?;
        let classes = head.vocabulary.len() + 1;
        let scores = f32_output(scores, &[1, encoded.valid, classes], "streaming CTC scores")
            .map_err(inference_error)?;
        self.collapse(&scores, classes, delta)
            .map_err(inference_error)?;
        #[cfg(test)]
        {
            delta.ctc_log_probs = scores;
        }
        Ok(())
    }
}

enum StreamDecoder {
    Rnnt(GreedyState),
    Ctc(CtcState),
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum WordStartAttribution {
    AuthorAlignment,
    MultilingualRawLexical,
}

struct HeadState {
    decoder: StreamDecoder,
    tokens: Vec<V4Token>,
    published: String,
    published_words: usize,
    evidence_confidence: Option<ConfidenceAccumulator>,
}
impl HeadState {
    fn new(
        profile: StreamProfile,
        style: TranscriptStyle,
        word_start: WordStartAttribution,
    ) -> Self {
        Self {
            decoder: match profile.head() {
                PackHead::Rnnt => StreamDecoder::Rnnt(GreedyState::new(profile.blank(style))),
                PackHead::Ctc => StreamDecoder::Ctc(CtcState::default()),
            },
            tokens: Vec::new(),
            published: String::new(),
            published_words: 0,
            evidence_confidence: (word_start == WordStartAttribution::MultilingualRawLexical)
                .then(ConfidenceAccumulator::default),
        }
    }
    fn frame_offset(&self) -> usize {
        match &self.decoder {
            StreamDecoder::Rnnt(state) => state.frame_offset,
            StreamDecoder::Ctc(state) => state.frame_offset,
        }
    }
    #[cfg(test)]
    fn greedy(&self) -> &GreedyState {
        match &self.decoder {
            StreamDecoder::Rnnt(state) => state,
            StreamDecoder::Ctc(_) => panic!("expected RNNT oracle state"),
        }
    }
    fn advance(
        &mut self,
        head: &StreamHead,
        profile_style: (StreamProfile, TranscriptStyle),
        encoded: Option<&Encoded>,
        samples: usize,
        final_packet: bool,
        cancel: Option<&AtomicBool>,
    ) -> Result<V4StreamingDelta, GigasttError> {
        let mut delta = V4StreamingDelta::empty();
        if let Some(encoded) = encoded {
            match (&mut self.decoder, head) {
                (StreamDecoder::Rnnt(state), StreamHead::Rnnt(head)) => {
                    let (profile, style) = profile_style;
                    let trajectory = match profile {
                        StreamProfile::V4 => decode::greedy_block(
                            head.predictor.as_ref(),
                            head.joiner.as_ref(),
                            encoded,
                            state,
                            cancel,
                        ),
                        StreamProfile::Multilingual => decode::greedy_multilingual_block(
                            head.predictor.as_ref(),
                            head.joiner.as_ref(),
                            encoded,
                            style,
                            state,
                            cancel,
                        ),
                        StreamProfile::Ctc => {
                            return Err(inference_error(anyhow::anyhow!(
                                "streaming decoder profile mismatch"
                            )));
                        }
                    }?;
                    delta.tokens = trajectory.tokens;
                    #[cfg(test)]
                    {
                        delta.trace = trajectory.trace;
                    }
                }
                (StreamDecoder::Ctc(state), StreamHead::Ctc(head)) => {
                    state.advance(head, encoded, &mut delta, cancel)?
                }
                _ => {
                    return Err(inference_error(anyhow::anyhow!(
                        "streaming decoder profile mismatch"
                    )));
                }
            }
            self.tokens.extend_from_slice(&delta.tokens);
        }
        // The publishable prefix depends only on tokens, not packet count.
        // Avoid re-decoding an unchanged history on blank-only packets.
        if delta.tokens.is_empty() && !final_packet {
            return Ok(delta);
        }
        let mut count = self.tokens.len();
        if !final_packet {
            count = 0;
            for (index, token) in self.tokens.iter().enumerate().rev() {
                let piece = head.piece(token.id).map_err(inference_error)?;
                if piece == " " || piece.starts_with('▁') {
                    count = if piece == " " { index + 1 } else { index };
                    break;
                }
            }
        }
        let tokens = &self.tokens[..count];
        let ids: Vec<_> = tokens.iter().map(|token| token.id).collect();
        let frames: Vec<_> = tokens.iter().map(|token| token.frame).collect();
        let text = head.text(&ids).map_err(inference_error)?;
        // The upstream helper computes a character-count suffix; a rewrite
        // of already published text is not a representable append-only delta.
        delta.text = text
            .strip_prefix(&self.published)
            .context("v4 streaming publication rewrites an earlier prefix")
            .map_err(inference_error)?
            .to_owned();
        let pieces = ids
            .iter()
            .map(|&id| head.piece(id))
            .collect::<AnyResult<Vec<_>>>()
            .map_err(inference_error)?;
        let groups = group_word_spans_at(pieces.iter().copied(), &frames, |frame| {
            (frame < self.frame_offset()).then_some((
                frame as f64 * FRAME_SECONDS,
                (frame + 1) as f64 * FRAME_SECONDS,
            ))
        })
        .map_err(inference_error)?;
        if groups.len() < self.published_words {
            return Err(inference_error(anyhow::anyhow!(
                "v4 streaming publication removes completed words"
            )));
        }
        for (index, (word, span)) in groups.iter().enumerate().skip(self.published_words) {
            let end = if final_packet {
                word.end.min(samples as f64 / SAMPLE_RATE as f64)
            } else {
                word.end
            };
            let confidence = (tokens[span.clone()]
                .iter()
                .map(|t| t.confidence)
                .sum::<f64>()
                / span.len() as f64) as f32;
            let start = if let Some(evidence) = &mut self.evidence_confidence {
                evidence.add(confidence, word.start, end);
                index
                    .checked_sub(1)
                    .and_then(|previous| {
                        lexical_start_after_shared_delimiter(
                            &pieces,
                            &frames,
                            &groups[previous].1,
                            span,
                        )
                    })
                    .map(|frame| frame as f64 * FRAME_SECONDS)
                    .filter(|&start| start <= end)
                    .unwrap_or(word.start)
            } else {
                word.start
            };
            delta.words.push(WordInfo::new(
                word.text.clone(),
                start,
                end,
                confidence,
                None,
            ));
        }
        self.published = text;
        self.published_words = groups.len();
        Ok(delta)
    }
}

/// A bare delimiter sharing the preceding word's last lexical frame does not
/// establish the next word's onset. Require the following lexical piece to
/// supply its own later frame, and keep both pieces in the confidence span.
fn lexical_start_after_shared_delimiter(
    pieces: &[&str],
    frames: &[usize],
    preceding: &std::ops::Range<usize>,
    current: &std::ops::Range<usize>,
) -> Option<usize> {
    let previous = current.start.checked_sub(1)?;
    let [delimiter, first, ..] = &pieces[current.clone()] else {
        return None;
    };
    let is_lexical = |piece: &str| {
        piece
            .strip_prefix('▁')
            .unwrap_or(piece)
            .chars()
            .next()
            .is_some_and(char::is_alphanumeric)
    };
    let first_frame = frames[current.start + 1];
    (preceding.end == current.start
        && *delimiter == "▁"
        && is_lexical(pieces[previous])
        && is_lexical(first)
        && frames[previous] == frames[current.start]
        && first_frame > frames[current.start])
        .then_some(first_frame)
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
    /// Load a side-loaded verified streaming pack and explicit local MKL runtime.
    pub fn load(pack_dir: &Path, mkl_runtime_dir: &Path) -> Result<Self, GigasttError> {
        let pack = QualifiedV4StreamingPack::load(pack_dir)
            .map_err(|e| model_error(pack_dir.display().to_string(), e))?;
        Self::from_pack(&pack, mkl_runtime_dir)
    }
    /// Load verified graph/tokenizer bytes from a validated streaming pack.
    pub fn from_pack(
        pack: &QualifiedV4StreamingPack,
        mkl_runtime_dir: &Path,
    ) -> Result<Self, GigasttError> {
        let load = || -> AnyResult<Self> {
            let frontend = V4Frontend::from_streaming_pack(pack, mkl_runtime_dir)?;
            Ok(Self {
                mel: Box::new(move |pcm| Ok(frontend.compute(pcm)?.values)),
                front: load_verified_streaming_cpu(pack.read_graph_bytes(Role::Frontend)?)?,
                step: load_verified_streaming_cpu(pack.read_graph_bytes(Role::Step)?)?,
                e2e: StreamHead::Rnnt(Box::new(Head::load(pack, TranscriptStyle::E2e)?)),
                raw: StreamHead::Rnnt(Box::new(Head::load(pack, TranscriptStyle::Raw)?)),
                request: Mutex::new(()),
                active: AtomicUsize::new(0),
                pack_identity: pack.identity().to_owned(),
                profile: StreamProfile::V4,
            })
        };
        load().map_err(|e| {
            model_error(
                format!("qualified v4 streaming pack {}", pack.identity()),
                e,
            )
        })
    }
    /// Explicitly load a distinct pinned CTC streaming profile. No RNNT fallback.
    pub fn load_ctc(pack_dir: &Path, mkl_runtime_dir: &Path) -> Result<Self, GigasttError> {
        let pack = QualifiedV4CtcStreamingPack::load(pack_dir)
            .map_err(|e| model_error(pack_dir.display().to_string(), e))?;
        Self::from_ctc_pack(&pack, mkl_runtime_dir)
    }
    /// Load the exact verified native CTC graph group and independent heads.
    pub fn from_ctc_pack(
        pack: &QualifiedV4CtcStreamingPack,
        mkl_runtime_dir: &Path,
    ) -> Result<Self, GigasttError> {
        let load = || -> AnyResult<Self> {
            let frontend = V4Frontend::from_ctc_streaming_pack(pack, mkl_runtime_dir)?;
            Ok(Self {
                mel: Box::new(move |pcm| Ok(frontend.compute(pcm)?.values)),
                front: load_verified_ctc_streaming_cpu(pack.read_graph(CtcRole::Frontend)?)?,
                step: load_verified_ctc_streaming_cpu(pack.read_graph(CtcRole::Step)?)?,
                e2e: StreamHead::Ctc(CtcHead::load(pack, TranscriptStyle::E2e)?),
                raw: StreamHead::Ctc(CtcHead::load(pack, TranscriptStyle::Raw)?),
                request: Mutex::new(()),
                active: AtomicUsize::new(0),
                pack_identity: pack.identity().to_owned(),
                profile: StreamProfile::Ctc,
            })
        };
        load().map_err(|e| {
            model_error(
                format!("qualified v4 CTC streaming pack {}", pack.identity()),
                e,
            )
        })
    }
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
        self.start_internal(context, styles, None, WordStartAttribution::AuthorAlignment)
    }
    fn start_internal(
        self: &Arc<Self>,
        context: V4StreamContext,
        styles: V4StreamingStyles,
        hint: Option<LanguageHint>,
        raw_word_start: WordStartAttribution,
    ) -> Result<V4StreamingSession, GigasttError> {
        if (self.profile == StreamProfile::Multilingual) != hint.is_some() {
            return Err(GigasttError::InvalidInput {
                message: "streaming model family and conditioning disagree".into(),
            });
        }
        self.active
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |count| {
                (count < V4_STREAM_MAX_SESSIONS).then_some(count + 1)
            })
            .map_err(|_| GigasttError::InvalidInput {
                message: "v4 streaming session limit reached".into(),
            })?;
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
        decode::check_cancel(cancel)?;
        if pcm.len() > V4_STREAM_MAX_PACKET_SAMPLES || pcm.iter().any(|x| !x.is_finite()) {
            return Err(GigasttError::InvalidAudio {
                reason: "v4 streaming packet must be finite mono 16 kHz PCM, at most 16000 samples"
                    .into(),
            });
        }
        let samples = state
            .samples
            .checked_add(pcm.len())
            .filter(|&n| n <= V4_STREAM_MAX_SESSION_SAMPLES)
            .ok_or_else(|| GigasttError::AudioTooLong {
                observed_secs: (state.samples as f64 + pcm.len() as f64) / SAMPLE_RATE as f64,
                limit_secs: V4_STREAM_MAX_SESSION_SAMPLES as f64 / SAMPLE_RATE as f64,
            })?;
        let slot = acquire_request_slot(&self.engine.request, cancel)?;
        let result = state.process(
            &self.engine,
            (self.context, self.hint),
            pcm,
            samples,
            final_packet,
            cancel,
        );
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
    /// Explicitly load a verified conditioned streaming pack and pinned local MKL runtime.
    pub fn load(pack_dir: &Path, mkl_runtime_dir: &Path) -> Result<Self, GigasttError> {
        let pack = QualifiedMultilingualStreamingPack::load(pack_dir)
            .map_err(|e| model_error(pack_dir.display().to_string(), e))?;
        Self::from_pack(&pack, mkl_runtime_dir)
    }
    /// Construct only from the distinct qualified streaming descriptor, not a full-context pack.
    pub fn from_pack(
        pack: &QualifiedMultilingualStreamingPack,
        mkl_runtime_dir: &Path,
    ) -> Result<Self, GigasttError> {
        let load = || -> AnyResult<V4StreamingEngine> {
            let frontend = V4Frontend::open(mkl_runtime_dir)?;
            Ok(V4StreamingEngine {
                mel: Box::new(move |pcm| Ok(frontend.compute(pcm)?.values)),
                front: load_multilingual_streaming_cpu(pack.read_graph_bytes(Role::Frontend)?)?,
                step: load_multilingual_streaming_cpu(pack.read_graph_bytes(Role::Step)?)?,
                raw: StreamHead::Rnnt(Box::new(Head::load_multilingual(
                    pack,
                    TranscriptStyle::Raw,
                )?)),
                e2e: StreamHead::Rnnt(Box::new(Head::load_multilingual(
                    pack,
                    TranscriptStyle::E2e,
                )?)),
                request: Mutex::new(()),
                active: AtomicUsize::new(0),
                pack_identity: pack.identity().to_owned(),
                profile: StreamProfile::Multilingual,
            })
        };
        Ok(Self {
            shared: Arc::new(load().map_err(|e| {
                model_error(
                    format!(
                        "qualified Multilingual-v2 streaming pack {}",
                        pack.identity()
                    ),
                    e,
                )
            })?),
        })
    }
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
                Some(hint),
                WordStartAttribution::MultilingualRawLexical,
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

fn zeros(shapes: &[&[usize]]) -> Result<Vec<Tensor>, GigasttError> {
    shapes
        .iter()
        .map(|shape| f32_tensor(shape, vec![0.0; shape.iter().product()]))
        .collect()
}

#[derive(Default, Debug)]
#[cfg(test)]
struct PacketTrace {
    feature_input: Vec<f32>,
    new_mel: Vec<f32>,
    ready_mel: Vec<f32>,
    padded_mel: Vec<f32>,
    pre_encoded: Vec<f32>,
    encoded_physical: Vec<f32>,
    encoded_valid: Vec<f32>,
    valid_mel: usize,
    physical_mel: usize,
    valid_encoded: usize,
    physical_encoded: usize,
    language_vector: Vec<f32>,
}

struct State {
    samples: usize,
    finished: bool,
    wave: Vec<f32>,
    pending: Vec<f32>,
    position: usize,
    cache_valid: usize,
    front: Vec<Tensor>,
    layers: Vec<Tensor>,
    raw: Option<HeadState>,
    e2e: Option<HeadState>,
}
impl State {
    fn new(
        styles: V4StreamingStyles,
        profile: StreamProfile,
        raw_word_start: WordStartAttribution,
    ) -> Result<Self, GigasttError> {
        Ok(Self {
            samples: 0,
            finished: false,
            wave: Vec::new(),
            pending: Vec::new(),
            position: 0,
            cache_valid: 0,
            front: zeros(profile.front())?,
            layers: zeros(profile.layers())?,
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
    fn empty_packet(&self) -> V4StreamingPacket {
        V4StreamingPacket {
            raw: self.raw.as_ref().map(|_| V4StreamingDelta::empty()),
            e2e: self.e2e.as_ref().map(|_| V4StreamingDelta::empty()),
            samples: self.samples,
            encoded_frames: self.position,
            finished: self.finished,
            #[cfg(test)]
            trace: PacketTrace::default(),
        }
    }
    fn process(
        &mut self,
        engine: &V4StreamingEngine,
        selection: (V4StreamContext, Option<LanguageHint>),
        pcm: &[f32],
        samples: usize,
        final_packet: bool,
        cancel: Option<&AtomicBool>,
    ) -> Result<V4StreamingPacket, GigasttError> {
        #[cfg(test)]
        let mut trace = PacketTrace::default();
        let (context, hint) = selection;
        decode::check_cancel(cancel)?;
        self.wave.extend_from_slice(pcm);
        let frames = complete_mel_frames(self.wave.len());
        let new_mel = if frames == 0 {
            Vec::new()
        } else {
            let count = (frames - 1) * HOP + WINDOW;
            #[cfg(test)]
            {
                trace.feature_input = self.wave[..count].to_vec();
            }
            let mel = (engine.mel)(&self.wave[..count]);
            decode::check_cancel(cancel)?;
            let mel = mel.map_err(inference_error)?;
            if mel.len() != MELS * frames || mel.iter().any(|v| !v.is_finite()) {
                return Err(inference_error(anyhow::anyhow!(
                    "invalid v4 streaming mel tensor"
                )));
            }
            self.wave.drain(..frames * HOP);
            mel
        };
        #[cfg(test)]
        {
            trace.new_mel = new_mel.clone();
        }
        let ready = take_mel(
            &mut self.pending,
            new_mel,
            context.mel_block(),
            final_packet,
        );
        let encoded = if ready.valid == 0 {
            None
        } else {
            #[cfg(test)]
            {
                trace.valid_mel = ready.valid;
                trace.physical_mel = ready.physical;
                trace.ready_mel = ready
                    .values
                    .chunks_exact(ready.physical)
                    .flat_map(|row| row[..ready.valid].iter().copied())
                    .collect();
                trace.padded_mel = ready.values.clone();
            }
            let encoded = self.encode(
                engine,
                context,
                hint,
                ready,
                cancel,
                #[cfg(test)]
                &mut trace,
            )?;
            Some(encoded)
        };
        // Match the official saved head order. Neither head is returned if
        // the other selected head fails or cancellation arrives.
        let e2e = self
            .e2e
            .as_mut()
            .map(|state| {
                state.advance(
                    &engine.e2e,
                    (engine.profile, TranscriptStyle::E2e),
                    encoded.as_ref(),
                    samples,
                    final_packet,
                    cancel,
                )
            })
            .transpose()?;
        let raw = self
            .raw
            .as_mut()
            .map(|state| {
                state.advance(
                    &engine.raw,
                    (engine.profile, TranscriptStyle::Raw),
                    encoded.as_ref(),
                    samples,
                    final_packet,
                    cancel,
                )
            })
            .transpose()?;
        decode::check_cancel(cancel)?;
        self.samples = samples;
        self.finished = final_packet;
        Ok(V4StreamingPacket {
            raw,
            e2e,
            samples,
            encoded_frames: self.position,
            finished: final_packet,
            #[cfg(test)]
            trace,
        })
    }
    fn encode(
        &mut self,
        engine: &V4StreamingEngine,
        context: V4StreamContext,
        hint: Option<LanguageHint>,
        ready: ReadyMel,
        cancel: Option<&AtomicBool>,
        #[cfg(test)] trace: &mut PacketTrace,
    ) -> Result<Encoded, GigasttError> {
        let channels = engine.profile.channels();
        let valid = ready.valid.div_ceil(4);
        let physical = ready.physical / 4;
        let mut front_inputs = vec![
            f32_tensor(&[1, MELS, ready.physical], ready.values)?,
            scalar(ready.valid)?,
        ];
        front_inputs.append(&mut self.front);
        let outputs = run_session(engine.front.as_ref(), &front_inputs, cancel)?;
        let (pre_encoded, next_front) = acoustic_outputs(
            outputs,
            &[1, physical, channels],
            valid,
            engine.profile.front(),
            None,
        )
        .map_err(inference_error)?;
        drop(front_inputs);
        self.front = next_front;
        #[cfg(test)]
        {
            trace.pre_encoded = pre_encoded.clone();
        }
        let next_position = self.position + valid;
        let next_valid = (self.cache_valid + valid).min(V4_STREAMING_LEFT_CONTEXT_FRAMES);
        let mut step_inputs = vec![
            f32_tensor(&[1, physical, channels], pre_encoded)?,
            scalar(valid)?,
            scalar(context.context_frames())?,
            scalar(self.position)?,
            scalar(self.cache_valid)?,
        ];
        if let Some(hint) = hint {
            let input = f32_tensor(&[1, 32], hint.as_vector().to_vec())?;
            #[cfg(test)]
            {
                trace.language_vector = input
                    .view()
                    .data()
                    .as_f32()
                    .context("conditioning tensor")
                    .map_err(inference_error)?
                    .to_vec();
            }
            step_inputs.push(input);
        }
        step_inputs.append(&mut self.layers);
        let outputs = run_session(engine.step.as_ref(), &step_inputs, cancel)?;
        let (data, next_layers) = acoustic_outputs(
            outputs,
            &[1, channels, physical],
            valid,
            engine.profile.layers(),
            Some((next_position, next_valid)),
        )
        .map_err(inference_error)?;
        self.layers = next_layers;
        self.position = next_position;
        self.cache_valid = next_valid;
        #[cfg(test)]
        {
            trace.encoded_physical = data.clone();
            trace.valid_encoded = valid;
            trace.physical_encoded = physical;
        }
        let encoded = Encoded {
            data,
            physical,
            valid,
            channels,
        }
        .valid_prefix();
        #[cfg(test)]
        {
            trace.encoded_valid = encoded.data.clone();
        }
        Ok(encoded)
    }
}

fn scalar(value: usize) -> Result<Tensor, GigasttError> {
    i64_tensor(
        &[1],
        vec![i64::try_from(value).map_err(|e| inference_error(e.into()))?],
    )
}
fn expect_scalar(tensor: Tensor, expected: usize) -> AnyResult<()> {
    ensure!(
        tensor.shape().dims() == [1],
        "invalid v4 streaming scalar shape"
    );
    let TensorData::I64(values) = tensor.into_data() else {
        anyhow::bail!("invalid v4 streaming scalar type");
    };
    ensure!(
        values == [i64::try_from(expected)?],
        "v4 streaming scalar mismatch"
    );
    Ok(())
}
fn acoustic_outputs(
    outputs: Vec<Tensor>,
    shape: &[usize],
    valid: usize,
    cache_shapes: &[&[usize]],
    step: Option<(usize, usize)>,
) -> AnyResult<(Vec<f32>, Vec<Tensor>)> {
    ensure!(
        outputs.len() == 2 + cache_shapes.len() + if step.is_some() { 2 } else { 0 },
        "v4 streaming output count mismatch"
    );
    let mut outputs = outputs.into_iter();
    let data = f32_output(
        outputs.next().context("missing v4 acoustic output")?,
        shape,
        "v4 streaming acoustic output",
    )?;
    expect_scalar(outputs.next().context("missing v4 encoded length")?, valid)?;
    if let Some((position, cache_valid)) = step {
        expect_scalar(
            outputs.next().context("missing v4 next_position")?,
            position,
        )?;
        expect_scalar(
            outputs.next().context("missing v4 next_cache_valid")?,
            cache_valid,
        )?;
    }
    let mut caches = Vec::with_capacity(cache_shapes.len());
    for (tensor, shape) in outputs.zip(cache_shapes) {
        ensure!(
            tensor.shape().dims() == *shape
                && tensor
                    .view()
                    .data()
                    .as_f32()
                    .is_some_and(|vals| vals.iter().all(|x| x.is_finite())),
            "invalid v4 streaming cache output"
        );
        caches.push(tensor);
    }
    Ok((data, caches))
}
fn complete_mel_frames(samples: usize) -> usize {
    if samples < WINDOW {
        0
    } else {
        (samples - WINDOW) / HOP + 1
    }
}
struct ReadyMel {
    values: Vec<f32>,
    valid: usize,
    physical: usize,
}
fn take_mel(
    pending: &mut Vec<f32>,
    new_mel: Vec<f32>,
    block: usize,
    final_packet: bool,
) -> ReadyMel {
    let prior = pending.len() / MELS;
    let new = new_mel.len() / MELS;
    let total = prior + new;
    let valid = if final_packet {
        total
    } else {
        total / block * block
    };
    let physical = valid.div_ceil(block) * block;
    let mut ready = Vec::with_capacity(MELS * physical);
    let mut carry = Vec::with_capacity(MELS * (total - valid));
    for m in 0..MELS {
        let combined = pending[m * prior..(m + 1) * prior]
            .iter()
            .chain(&new_mel[m * new..(m + 1) * new])
            .copied();
        ready.extend(combined.clone().take(valid));
        ready.resize(ready.len() + physical - valid, 0.0);
        carry.extend(combined.skip(valid));
    }
    *pending = carry;
    ReadyMel {
        values: ready,
        valid,
        physical,
    }
}

#[cfg(all(test, not(miri)))]
mod oracle;
#[cfg(all(test, not(miri)))]
mod tests;
