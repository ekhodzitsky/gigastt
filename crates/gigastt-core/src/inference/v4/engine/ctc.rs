//! Full-context CTC with literal characters and scores from actual log-probabilities.

use super::{V4FrameGrid, V4Pcm, V4Token, acquire_request_slot, inference_error, model_error};
use crate::{
    error::GigasttError,
    inference::v4::{V4Frontend, encoder::Encoder, session},
    model::{CtcArtifactRole, QualifiedV4CtcPack, TranscriptStyle},
    runtime::{RuntimeSession, Tensor, ort::v4::load_verified_ctc_cpu},
    transcript::{WordInfo, aggregate_confidence},
    wordpiece::unicode::is_unicode_punctuation,
};
use anyhow::{Context, Result as AnyResult, ensure};
use parking_lot::Mutex;
use std::{path::Path, sync::atomic::AtomicBool};

/// Literal full-context CTC output, including emitted characters.
#[derive(Debug, Clone)]
pub struct V4CtcTranscription {
    /// Explicitly selected output style.
    pub style: TranscriptStyle,
    /// Exact concatenated characters after CTC collapse (spaces included).
    pub text: String,
    /// Nonblank emitted character IDs, first frames, and actual selected scores.
    pub tokens: Vec<V4Token>,
    /// Space-delimited words with bounds based on spoken characters.
    pub words: Vec<WordInfo>,
    /// Physical and valid sample, Mel and encoder geometry.
    pub grid: V4FrameGrid,
    /// Duration of the valid audio prefix.
    pub duration_s: f64,
    /// Duration-weighted word confidence; not calibrated.
    pub confidence: Option<f32>,
    #[cfg(test)]
    labels: Vec<usize>,
    #[cfg(test)]
    log_probs: Vec<f32>,
    #[cfg(test)]
    word_spans: Vec<std::ops::Range<usize>>,
}

/// Both CTC styles from a single full-context encoder inference.
#[derive(Debug, Clone)]
pub struct V4CtcDualTranscription {
    /// Unformatted style.
    pub raw: V4CtcTranscription,
    /// Formatted style.
    pub e2e: V4CtcTranscription,
    #[cfg(test)]
    features: Vec<f32>,
    #[cfg(test)]
    encoded: Tensor,
}

struct CtcHead {
    session: Box<dyn RuntimeSession>,
    style: TranscriptStyle,
    vocabulary: Vec<char>,
}

impl CtcHead {
    fn load(pack: &QualifiedV4CtcPack, style: TranscriptStyle) -> AnyResult<Self> {
        let role = match style {
            TranscriptStyle::Raw => CtcArtifactRole::RawCtc,
            TranscriptStyle::E2e => CtcArtifactRole::E2eCtc,
        };
        Ok(Self {
            vocabulary: pack.vocabulary(style)?,
            session: load_verified_ctc_cpu(pack.read_graph(role)?)?,
            style,
        })
    }

    fn decode(
        &self,
        encoded: &Tensor,
        grid: V4FrameGrid,
        cancel: Option<&AtomicBool>,
    ) -> Result<V4CtcTranscription, GigasttError> {
        let outputs =
            session::run_session(self.session.as_ref(), std::slice::from_ref(encoded), cancel)?;
        let [values]: [Tensor; 1] = outputs
            .try_into()
            .map_err(|_| inference_error(anyhow::anyhow!("expected one v4 CTC score tensor")))?;
        let log_probs = session::f32_output(
            values,
            &[1, grid.encoder_frames(), self.vocabulary.len() + 1],
            "v4 CTC log probabilities",
        )
        .map_err(inference_error)?;
        let result =
            interpret(&log_probs, &self.vocabulary, self.style, grid).map_err(inference_error)?;
        session::check_cancel(cancel)?;
        Ok(result)
    }
}

fn interpret(
    log_probs: &[f32],
    vocab: &[char],
    style: TranscriptStyle,
    grid: V4FrameGrid,
) -> AnyResult<V4CtcTranscription> {
    let classes = vocab.len() + 1;
    ensure!(
        vocab.first() == Some(&' ') && log_probs.len() == grid.encoder_frames() * classes,
        "unexpected v4 CTC geometry"
    );
    ensure!(
        log_probs.iter().all(|x| x.is_finite()),
        "non-finite v4 CTC log probability"
    );
    let mut out = V4CtcTranscription {
        style,
        text: String::new(),
        tokens: Vec::new(),
        words: Vec::new(),
        grid,
        duration_s: grid.valid_samples() as f64 / super::super::SAMPLE_RATE as f64,
        confidence: None,
        #[cfg(test)]
        labels: Vec::new(),
        #[cfg(test)]
        log_probs: Vec::new(),
        #[cfg(test)]
        word_spans: Vec::new(),
    };
    out.collapse(log_probs, vocab)?;
    out.confidence = aggregate_confidence(&out.words);
    #[cfg(test)]
    out.log_probs.extend_from_slice(log_probs);
    Ok(out)
}

/// Blank resets repetition. Reject invalid emissions before changing the carry.
pub(in crate::inference::v4) fn collapse_frame(
    row: &[f32],
    id: usize,
    previous: &mut Option<usize>,
    frame: usize,
) -> Result<Option<V4Token>, f32> {
    let emit = id != row.len() - 1 && *previous != Some(id);
    let logp = row[id];
    if emit && (!logp.is_finite() || logp > 0.0) {
        return Err(logp);
    }
    *previous = Some(id);
    Ok(emit.then(|| V4Token {
        id,
        frame,
        confidence: f64::from(logp).exp(),
    }))
}

impl V4CtcTranscription {
    fn collapse(&mut self, log_probs: &[f32], vocab: &[char]) -> AnyResult<()> {
        let mut previous = None;
        let mut word = String::new();
        let mut start = 0;
        let rows = log_probs
            .chunks_exact(vocab.len() + 1)
            .take(self.grid.valid_encoder_frames());
        for (frame, row) in rows.enumerate() {
            let id = session::argmax_first(row);
            #[cfg(test)]
            self.labels.push(id);
            let Some(token) = collapse_frame(row, id, &mut previous, frame)
                .map_err(|_| anyhow::anyhow!("invalid positive v4 CTC selected log probability"))?
            else {
                continue;
            };
            let piece = vocab[id];
            self.text.push(piece);
            if piece == ' ' {
                self.finish_word(start, std::mem::take(&mut word))?;
                start = self.tokens.len() + 1;
            } else {
                word.push(piece);
            }
            self.tokens.push(token);
        }
        self.finish_word(start, word)
    }

    fn finish_word(&mut self, start: usize, word: String) -> AnyResult<()> {
        if !word.is_empty() {
            let tokens = &self.tokens[start..];
            self.words.push(make_word(word, tokens, &self.grid)?);
            #[cfg(test)]
            self.word_spans.push(start..self.tokens.len());
        }
        Ok(())
    }
}

fn make_word(text: String, tokens: &[V4Token], grid: &V4FrameGrid) -> AnyResult<WordInfo> {
    let frames = tokens
        .iter()
        .zip(text.chars())
        .filter_map(|(token, ch)| (!is_unicode_punctuation(ch)).then_some(token.frame));
    let (start, end) = super::words::speech_bounds(frames, grid)
        .or_else(|| super::words::speech_bounds(tokens.iter().map(|t| t.frame), grid))
        .context("invalid v4 CTC word bounds")?;
    let mean = tokens.iter().map(|t| t.confidence).sum::<f64>() / tokens.len() as f64;
    Ok(WordInfo::new(text, start, end, mean as f32, None))
}

/// Explicit local GigaAM v4 CTC CPU FP32 engine, not a legacy model variant.
///
/// One encoder and both exact CTC heads are loaded. No warmup, streaming,
/// optimized-cache reuse, download, provider fallback, or alternate decoding.
pub struct V4CtcEngine {
    frontend: V4Frontend,
    encoder: Box<dyn RuntimeSession>,
    raw: CtcHead,
    e2e: CtcHead,
    request: Mutex<()>,
    pack_identity: String,
}

impl V4CtcEngine {
    /// Verify a local CTC pack and load its CPU graphs and MKL frontend.
    pub fn load(pack_dir: &Path, mkl_runtime_dir: &Path) -> Result<Self, GigasttError> {
        Self::load_with_runtime(pack_dir, Some(mkl_runtime_dir))
    }

    /// With `v4-portable`, an absent MKL directory selects the Rust frontend.
    pub fn load_with_runtime(
        pack_dir: &Path,
        mkl_runtime_dir: Option<&Path>,
    ) -> Result<Self, GigasttError> {
        let pack = QualifiedV4CtcPack::load(pack_dir)
            .map_err(|e| model_error(pack_dir.display().to_string(), e))?;
        Self::from_pack_with_runtime(&pack, mkl_runtime_dir)
    }

    /// Load a validated CTC pack, reverifying the consumed configuration and graphs.
    pub fn from_pack(
        pack: &QualifiedV4CtcPack,
        mkl_runtime_dir: &Path,
    ) -> Result<Self, GigasttError> {
        Self::from_pack_with_runtime(pack, Some(mkl_runtime_dir))
    }

    /// With `v4-portable`, an absent MKL directory selects the Rust frontend.
    pub fn from_pack_with_runtime(
        pack: &QualifiedV4CtcPack,
        mkl_runtime_dir: Option<&Path>,
    ) -> Result<Self, GigasttError> {
        let load = || -> AnyResult<Self> {
            Ok(Self {
                frontend: V4Frontend::with_mkl_dir(mkl_runtime_dir)?,
                encoder: load_verified_ctc_cpu(pack.read_graph(CtcArtifactRole::Encoder)?)?,
                raw: CtcHead::load(pack, TranscriptStyle::Raw)?,
                e2e: CtcHead::load(pack, TranscriptStyle::E2e)?,
                request: Mutex::new(()),
                pack_identity: pack.identity().to_owned(),
            })
        };
        load().map_err(|e| model_error(format!("qualified v4 CTC pack {}", pack.identity()), e))
    }

    /// Content identity of the verified pack, independent of filenames.
    pub fn pack_identity(&self) -> &str {
        &self.pack_identity
    }

    fn encode(
        &self,
        values: Vec<f32>,
        grid: &V4FrameGrid,
        cancel: Option<&AtomicBool>,
    ) -> Result<Tensor, GigasttError> {
        let encoded = Encoder::Bilingual(self.encoder.as_ref()).run(values, grid, cancel)?;
        session::f32_tensor(&[1, encoded.channels, encoded.physical], encoded.data)
    }

    /// Recognize the explicit style on 16 kHz PCM. A cancellation is checked
    /// at native call boundaries; it does not preempt in-flight ORT.
    pub fn transcribe(
        &self,
        input: V4Pcm<'_>,
        style: TranscriptStyle,
        cancel: Option<&AtomicBool>,
    ) -> Result<V4CtcTranscription, GigasttError> {
        let _slot = acquire_request_slot(&self.request, cancel)?;
        let features = super::native_features(&self.frontend, input, cancel)?;
        let encoded = self.encode(features.values, &features.grid, cancel)?;
        let head = match style {
            TranscriptStyle::Raw => &self.raw,
            TranscriptStyle::E2e => &self.e2e,
        };
        head.decode(&encoded, features.grid, cancel)
    }

    /// Recognize both CTC styles with one shared encoder. No partial result is
    /// returned if the second head fails or if the request is cancelled.
    pub fn transcribe_both(
        &self,
        input: V4Pcm<'_>,
        cancel: Option<&AtomicBool>,
    ) -> Result<V4CtcDualTranscription, GigasttError> {
        let _slot = acquire_request_slot(&self.request, cancel)?;
        let features = super::native_features(&self.frontend, input, cancel)?;
        #[cfg(test)]
        let saved_features = features.values.clone();
        let encoded = self.encode(features.values, &features.grid, cancel)?;
        let raw = self.raw.decode(&encoded, features.grid, cancel)?;
        let e2e = self.e2e.decode(&encoded, features.grid, cancel)?;
        session::check_cancel(cancel)?;
        Ok(V4CtcDualTranscription {
            raw,
            e2e,
            #[cfg(test)]
            features: saved_features,
            #[cfg(test)]
            encoded,
        })
    }
}

#[cfg(feature = "file-decode")]
impl V4CtcEngine {
    /// Decode a supported container to 16 kHz mono, then recognize one style.
    /// No implicit chunking, headerless codec, or channel separation.
    pub fn transcribe_file(
        &self,
        path: &Path,
        style: TranscriptStyle,
        cancel: Option<&AtomicBool>,
    ) -> Result<V4CtcTranscription, GigasttError> {
        let pcm = super::file::decode_file(path, None, cancel)?;
        self.transcribe(V4Pcm::full(&pcm), style, cancel)
    }

    /// Recognize a shared encoded file under the full-context 30-second limit.
    /// An additional finite positive limit may lower, but not raise, that cap.
    pub fn transcribe_bytes_with_limit(
        &self,
        bytes: bytes::Bytes,
        style: TranscriptStyle,
        cancel: Option<&AtomicBool>,
        max_audio_secs: Option<f64>,
    ) -> Result<V4CtcTranscription, GigasttError> {
        let pcm = super::file::decode_bytes(bytes, max_audio_secs, cancel)?;
        self.transcribe(V4Pcm::full(&pcm), style, cancel)
    }
}

#[cfg(all(test, not(miri)))]
#[path = "ctc/tests/oracle.rs"]
mod oracle;
#[cfg(test)]
mod tests;
