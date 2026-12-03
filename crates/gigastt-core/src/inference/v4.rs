//! SentencePiece, timestamp and optional MKL frontend contracts for the qualified v4 ABI.
//!
//! These APIs consume a verified pack, not a precision flag or legacy variant.
//! The optional v4 engine creates its own CPU sessions, independent of legacy inference.

use anyhow::{Context, Result, ensure};
use sentencepiece_rs::{ModelType, PieceType, SentencePieceProcessor};

use crate::model::{
    QualifiedMultilingualStreamingPack, QualifiedMultilingualV2Pack, QualifiedV4Pack,
    TranscriptStyle, multilingual_v2_abi,
};

mod multilingual;
pub use multilingual::{InvalidLanguageHint, LanguageHint};

/// Maximum source duration for the explicit GigaAM VAD profile.
pub const GIGAAM_VAD_MAX_INPUT_SECONDS: u64 = 120;

#[cfg(all(
    feature = "v4-mkl",
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
))]
mod frontend;
#[cfg(all(
    feature = "v4-mkl",
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
))]
pub use frontend::{V4Features, V4Frontend};

#[cfg(all(
    feature = "v4-mkl",
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
))]
mod engine;
#[cfg(all(
    feature = "v4-mkl",
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
))]
pub use engine::{
    MultilingualV2Engine, V4CtcDualTranscription, V4CtcEngine, V4CtcTranscription,
    V4DualTranscription, V4Engine, V4Pcm, V4Token, V4Transcription, V4VadTranscription,
};

#[cfg(all(
    feature = "v4-mkl",
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
))]
mod stream;
#[cfg(all(
    feature = "v4-mkl",
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
))]
pub use stream::{
    MultilingualV2StreamingEngine, MultilingualV2StreamingSession, V4_STREAM_MAX_PACKET_SAMPLES,
    V4_STREAM_MAX_SESSION_SAMPLES, V4_STREAM_MAX_SESSIONS, V4StreamingDelta, V4StreamingEngine,
    V4StreamingPacket, V4StreamingSession, V4StreamingStyles,
};

#[cfg(all(
    feature = "v4-mkl",
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
))]
mod vad;
#[cfg(all(
    feature = "v4-mkl",
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
))]
pub use vad::{GIGAAM_VAD_MAX_INPUT_SAMPLES, GigaamVad, GigaamVadSegment};

const WINDOW_SAMPLES: usize = 320;
const HOP_SAMPLES: usize = 160;
const SUBSAMPLING: usize = 4;
const SAMPLE_RATE: f64 = 16_000.0;
const PIECES: usize = 1024;

/// Physical and valid geometry of a batch-one, center=false v4 input.
///
/// Encoder lengths are expected from the pinned author encoder's subsampling;
/// the inference runtime verifies the returned encoder length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct V4FrameGrid {
    physical_samples: usize,
    valid_samples: usize,
}

impl V4FrameGrid {
    /// Construct a grid from actual 16 kHz samples and a valid prefix length.
    /// The author STFT rejects buffers shorter than one full window. A zero
    /// valid mel sequence is not an executable utterance in this profile.
    pub fn new(physical_samples: usize, valid_samples: usize) -> Result<Self> {
        ensure!(
            valid_samples >= WINDOW_SAMPLES && valid_samples <= physical_samples,
            "v4 requires at least one complete valid 320-sample window"
        );
        Ok(Self {
            physical_samples,
            valid_samples,
        })
    }

    fn frame_count(samples: usize) -> usize {
        (samples - WINDOW_SAMPLES) / HOP_SAMPLES + 1
    }

    /// Actual sample count, including any explicit padding supplied by the caller.
    pub fn physical_samples(&self) -> usize {
        self.physical_samples
    }

    /// Number of valid 16 kHz samples, excluding explicit padding.
    pub fn valid_samples(&self) -> usize {
        self.valid_samples
    }

    /// Physical time dimension of the log-mel tensor.
    pub fn mel_frames(&self) -> usize {
        Self::frame_count(self.physical_samples)
    }

    /// Valid mel length passed to the encoder.
    pub fn valid_mel_frames(&self) -> usize {
        Self::frame_count(self.valid_samples)
    }

    /// Expected physical encoder time dimension after causal subsampling.
    pub fn encoder_frames(&self) -> usize {
        self.mel_frames().div_ceil(SUBSAMPLING)
    }

    /// Expected valid encoder length after causal subsampling.
    pub fn valid_encoder_frames(&self) -> usize {
        self.valid_mel_frames().div_ceil(SUBSAMPLING)
    }

    /// Start sample of a physical center=false mel frame.
    pub fn mel_frame_start_sample(&self, frame: usize) -> Option<usize> {
        (frame < self.mel_frames()).then(|| frame * HOP_SAMPLES)
    }

    /// Author full-context timestamp step, using the valid utterance duration
    /// divided by the valid encoder length, not the nominal fixed 40 ms grid.
    pub fn frame_shift_seconds(&self) -> f64 {
        self.valid_samples as f64 / SAMPLE_RATE / self.valid_encoder_frames() as f64
    }

    /// Inclusive frame start and exclusive frame end relative to the utterance.
    pub fn frame_bounds(&self, frame: usize) -> Option<(f64, f64)> {
        if frame >= self.valid_encoder_frames() {
            return None;
        }
        let shift = self.frame_shift_seconds();
        Some((frame as f64 * shift, (frame + 1) as f64 * shift))
    }
}

/// Author-style word timing derived from literal SentencePiece strings.
/// No word confidence is fabricated by the tokenizer.
#[derive(Debug, Clone, PartialEq)]
pub struct V4WordTiming {
    /// Literal grouped pieces (which may include `<unk>` even if full decode
    /// uses the model-specific unknown surface).
    pub text: String,
    /// First constituent token frame, in seconds.
    pub start: f64,
    /// End of the last constituent token frame, in seconds.
    pub end: f64,
}

/// Tokenizer of one verified versioned RNNT transcript style.
///
/// The appended RNNT blank belongs to the decoder, outside the vocabulary.
/// The SentencePiece implementation is qualified only for the pinned models;
/// this is not a generic arbitrary-model tokenizer API.
pub struct V4Tokenizer {
    processor: SentencePieceProcessor,
    style: TranscriptStyle,
    pieces: usize,
}

impl V4Tokenizer {
    /// Load the selected tokenizer from the verified pack. The parser consumes
    /// the same bytes that are rehashed at this boundary, not a second open.
    pub fn from_pack(pack: &QualifiedV4Pack, style: TranscriptStyle) -> Result<Self> {
        Self::from_bytes(style, &pack.read_tokenizer_bytes(style)?)
    }

    fn from_bytes(style: TranscriptStyle, bytes: &[u8]) -> Result<Self> {
        Self::from_profile(style, bytes, PIECES, 0)
    }

    /// Read the independently qualified Multilingual-v2 tokenizer for this
    /// style. Its legal user-defined and whitespace pieces are not filtered.
    pub fn from_multilingual_v2_pack(
        pack: &QualifiedMultilingualV2Pack,
        style: TranscriptStyle,
    ) -> Result<Self> {
        let user_defined = match style {
            TranscriptStyle::Raw => 2,
            TranscriptStyle::E2e => 29,
        };
        Self::from_profile(
            style,
            &pack.read_tokenizer_bytes(style)?,
            multilingual_v2_abi(style).vocabulary_pieces,
            user_defined,
        )
    }

    /// Independently pinned streaming tokenizer for the conditioned model.
    pub fn from_multilingual_streaming_pack(
        pack: &QualifiedMultilingualStreamingPack,
        style: TranscriptStyle,
    ) -> Result<Self> {
        Self::from_profile(
            style,
            &pack.read_tokenizer_bytes(style)?,
            multilingual_v2_abi(style).vocabulary_pieces,
            match style {
                TranscriptStyle::Raw => 2,
                TranscriptStyle::E2e => 29,
            },
        )
    }

    fn from_profile(
        style: TranscriptStyle,
        bytes: &[u8],
        pieces: usize,
        user_defined: usize,
    ) -> Result<Self> {
        let processor = SentencePieceProcessor::from_serialized_model(bytes)
            .context("invalid v4 SentencePiece model")?;
        let model = processor.model();
        ensure!(
            model.model_type() == ModelType::Bpe && model.vocab_size() == pieces,
            "unexpected v4 SentencePiece model type or size"
        );
        ensure!(
            processor.unk_id() == 0
                && processor.bos_id().is_none()
                && processor.eos_id().is_none()
                && processor.pad_id().is_none(),
            "unexpected v4 special token IDs"
        );
        ensure!(
            model.pieces().iter().enumerate().all(|(id, piece)| {
                if id == 0 {
                    piece.kind == PieceType::Unknown
                } else {
                    matches!(piece.kind, PieceType::Normal | PieceType::UserDefined)
                }
            }) && model
                .pieces()
                .iter()
                .filter(|p| p.kind == PieceType::UserDefined)
                .count()
                == user_defined,
            "unexpected control or byte pieces in v4 SentencePiece vocabulary"
        );
        Ok(Self {
            processor,
            style,
            pieces,
        })
    }

    /// Selected independent transcript style.
    pub fn style(&self) -> TranscriptStyle {
        self.style
    }

    /// Number of actual SentencePiece entries, excluding RNNT blank.
    pub fn piece_count(&self) -> usize {
        self.pieces
    }

    /// Appended RNNT blank label, outside the SentencePiece vocabulary.
    pub fn blank_id(&self) -> usize {
        self.pieces
    }

    /// Unknown SentencePiece ID (not blank).
    pub fn unknown_id(&self) -> usize {
        self.processor.unk_id()
    }

    /// Apply the exact embedded identity normalization and BPE score merging.
    pub fn encode(&self, text: &str) -> Result<Vec<usize>> {
        self.processor
            .encode_to_ids(text)
            .context("v4 SentencePiece encode failed")
    }

    /// Decode a sequence of nonblank token IDs with the selected model's
    /// unknown-token and whitespace semantics. Blank/out-of-range is an error.
    pub fn decode(&self, ids: &[usize]) -> Result<String> {
        ensure!(
            ids.iter().all(|&id| id < self.pieces),
            "v4 token ID outside SentencePiece vocabulary"
        );
        self.processor
            .decode_ids(ids)
            .context("v4 SentencePiece decode failed")
    }

    /// Exact literal SentencePiece name; this is not singleton decoded text.
    pub fn id_to_piece(&self, id: usize) -> Result<&str> {
        ensure!(
            id < self.pieces,
            "v4 token ID outside SentencePiece vocabulary"
        );
        self.processor
            .id_to_piece(id)
            .context("v4 SentencePiece lookup failed")
    }

    /// Lookup a literal piece, returning the official unknown ID for missing pieces.
    pub fn piece_to_id(&self, piece: &str) -> usize {
        self.processor.piece_to_id(piece)
    }

    /// Group token IDs and their monotone relative encoder-frame indices on
    /// the author full-context utterance grid. This helper is deliberately
    /// distinct from `decode`: author word grouping uses literal pieces.
    pub fn words(
        &self,
        ids: &[usize],
        frames: &[usize],
        grid: &V4FrameGrid,
    ) -> Result<Vec<V4WordTiming>> {
        let pieces = ids
            .iter()
            .map(|&id| self.id_to_piece(id))
            .collect::<Result<Vec<_>>>()?;
        group_words(pieces.into_iter(), frames, grid)
    }

    #[cfg(all(
        feature = "v4-mkl",
        target_os = "linux",
        target_arch = "x86_64",
        target_env = "gnu"
    ))]
    fn word_infos(
        &self,
        ids: &[usize],
        frames: &[usize],
        probabilities: &[f64],
        grid: &V4FrameGrid,
    ) -> Result<(
        Vec<crate::transcript::WordInfo>,
        Vec<std::ops::Range<usize>>,
    )> {
        ensure!(
            probabilities.len() == ids.len()
                && probabilities.iter().all(|v| (0.0..=1.0).contains(v)),
            "invalid v4 token confidence"
        );
        let pieces = ids
            .iter()
            .map(|&id| self.id_to_piece(id))
            .collect::<Result<Vec<_>>>()?;
        let mut words = Vec::new();
        let mut spans = Vec::new();
        for (word, span) in group_word_spans(pieces.into_iter(), frames, grid)? {
            let confidence =
                (probabilities[span.clone()].iter().sum::<f64>() / span.len() as f64) as f32;
            words.push(crate::transcript::WordInfo::new(
                word.text, word.start, word.end, confidence, None,
            ));
            spans.push(span);
        }
        Ok((words, spans))
    }
}

fn group_words<'a>(
    pieces: impl Iterator<Item = &'a str>,
    frames: &[usize],
    grid: &V4FrameGrid,
) -> Result<Vec<V4WordTiming>> {
    Ok(group_word_spans(pieces, frames, grid)?
        .into_iter()
        .map(|(word, _)| word)
        .collect())
}

fn group_word_spans<'a>(
    pieces: impl Iterator<Item = &'a str>,
    frames: &[usize],
    grid: &V4FrameGrid,
) -> Result<Vec<(V4WordTiming, std::ops::Range<usize>)>> {
    group_word_spans_at(pieces, frames, |frame| grid.frame_bounds(frame))
}

fn group_word_spans_at<'a>(
    mut pieces: impl Iterator<Item = &'a str>,
    frames: &[usize],
    frame_bounds: impl Fn(usize) -> Option<(f64, f64)>,
) -> Result<Vec<(V4WordTiming, std::ops::Range<usize>)>> {
    ensure!(
        frames.windows(2).all(|pair| pair[0] <= pair[1]),
        "nonmonotone v4 token frames"
    );
    let mut words = Vec::new();
    let mut current = String::new();
    let mut span: Option<(f64, f64, std::ops::Range<usize>)> = None;
    let commit = |words: &mut Vec<(V4WordTiming, std::ops::Range<usize>)>,
                  current: &mut String,
                  span: &mut Option<(f64, f64, std::ops::Range<usize>)>| {
        let text = current.trim();
        if let Some((start, end, indices)) = span.take()
            && !text.is_empty()
        {
            words.push((
                V4WordTiming {
                    text: text.to_owned(),
                    start,
                    end,
                },
                indices,
            ));
        }
        current.clear();
    };
    for (index, &frame) in frames.iter().enumerate() {
        let piece = pieces.next().context("v4 token/frame count mismatch")?;
        let (start, end) =
            frame_bounds(frame).context("v4 token frame outside valid encoder length")?;
        let piece = if let Some(remainder) = piece.strip_prefix('▁') {
            commit(&mut words, &mut current, &mut span);
            remainder
        } else if piece == " " {
            commit(&mut words, &mut current, &mut span);
            continue;
        } else {
            piece
        };
        current.push_str(piece);
        if let Some((_, previous_end, indices)) = &mut span {
            *previous_end = end;
            indices.end = index + 1;
        } else {
            span = Some((start, end, index..index + 1));
        }
    }
    ensure!(pieces.next().is_none(), "v4 token/frame count mismatch");
    commit(&mut words, &mut current, &mut span);
    Ok(words)
}

#[cfg(all(test, not(miri)))]
mod tests;
