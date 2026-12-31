//! Explicit independently verified GigaAM VAD for original mono 16 kHz file PCM.

use std::{ops::Range, path::Path, sync::atomic::AtomicBool};

use super::{
    GIGAAM_VAD_MAX_INPUT_SECONDS, SUBSAMPLING, V4Frontend, complete_mel_frames,
    engine::{acquire_request_slot, inference_error, model_error},
    session,
};
use crate::{
    error::GigasttError,
    inference::{HOP_LENGTH as HOP, N_FFT as FFT, N_MELS, SECONDS_PER_FRAME as STEP_SECONDS},
    model::VerifiedGigaamVadGraph,
    runtime::{RuntimeSession, ort::v4::load_verified_vad_cpu},
};
use parking_lot::Mutex;

mod segmentation;

pub(super) use super::{FULL_CONTEXT_SAMPLES as MAX_SEGMENT_SAMPLES, SAMPLE_RATE as RATE};
const WINDOW_MEL: usize = 1_000;
/// The explicit VAD profile bounds decoded PCM and compute to two minutes.
pub const GIGAAM_VAD_MAX_INPUT_SAMPLES: usize = GIGAAM_VAD_MAX_INPUT_SECONDS as usize * RATE;

/// A nonoverlapping source-PCM segment selected by the official GigaAM VAD profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GigaamVadSegment {
    start: usize,
    end: usize,
}
impl GigaamVadSegment {
    /// Half-open indices into the original unpadded 16 kHz source.
    pub fn samples(self) -> Range<usize> {
        self.start..self.end
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Window {
    first: usize,
    last: usize,
    mel: usize,
}

fn windows(samples: usize) -> Vec<Window> {
    let total = complete_mel_frames(samples);
    (0..total)
        .step_by(WINDOW_MEL)
        .map(|start| {
            let mel = (total - start).min(WINDOW_MEL);
            let first = start * HOP;
            // While the ASR-independent VAD windows abut on the mel grid, their
            // waveform FFT support overlaps by 160 samples. No PCM is padded.
            let last = first + (mel - 1) * HOP + FFT;
            Window { first, last, mel }
        })
        .collect()
}

fn validate_sample_count(samples: usize) -> Result<(), GigasttError> {
    if samples > GIGAAM_VAD_MAX_INPUT_SAMPLES {
        return Err(GigasttError::AudioTooLong {
            observed_secs: samples as f64 / RATE as f64,
            limit_secs: (GIGAAM_VAD_MAX_INPUT_SAMPLES / RATE) as f64,
        });
    }
    Ok(())
}

fn validate_input(samples: &[f32], cancel: Option<&AtomicBool>) -> Result<(), GigasttError> {
    session::check_cancel(cancel)?;
    validate_sample_count(samples.len())?;
    if samples.iter().any(|p| !p.is_finite()) {
        return Err(GigasttError::InvalidAudio {
            reason: "GigaAM VAD PCM must be finite".into(),
        });
    }
    Ok(())
}

/// Optional explicit GigaAM VAD CPU FP32 sidecar. This does not replace Silero
/// or affect either ordinary full-context ASR or native streaming.
pub struct GigaamVad {
    frontend: V4Frontend,
    session: Box<dyn RuntimeSession>,
    request: Mutex<()>,
}

#[cfg(test)]
struct WindowTrace {
    window: Window,
    mel: Vec<f32>,
    logits: Vec<f32>,
}

struct Scored {
    probabilities: Vec<f32>,
    #[cfg(test)]
    trace: Vec<WindowTrace>,
}

impl GigaamVad {
    /// Verify and load the exact local VAD ONNX file and pinned MKL runtime.
    /// No default path resolution, download, mutable model cache or fallback.
    pub fn load(graph: &Path, mkl_runtime_dir: &Path) -> Result<Self, GigasttError> {
        Self::load_with_runtime(graph, Some(mkl_runtime_dir))
    }

    /// With `v4-portable`, an absent MKL directory selects the Rust frontend.
    pub fn load_with_runtime(
        graph: &Path,
        mkl_runtime_dir: Option<&Path>,
    ) -> Result<Self, GigasttError> {
        let load = || -> anyhow::Result<Self> {
            let graph = VerifiedGigaamVadGraph::read(graph)?;
            let frontend = V4Frontend::with_mkl_dir(mkl_runtime_dir)?;
            let session = load_verified_vad_cpu(graph)?;
            Ok(Self {
                frontend,
                session,
                request: Mutex::new(()),
            })
        };
        load().map_err(|e| model_error(graph.display().to_string(), e))
    }

    /// Ordered speech probabilities at the model's fixed 40 ms grid.
    /// Under 320 samples there is no full FFT frame and the result is empty.
    pub fn speech_probabilities(
        &self,
        samples: &[f32],
        cancel: Option<&AtomicBool>,
    ) -> Result<Vec<f32>, GigasttError> {
        Ok(self.score(samples, cancel)?.probabilities)
    }

    /// Plan bounded 30-second author segments, using only original PCM indices.
    pub fn segments(
        &self,
        samples: &[f32],
        cancel: Option<&AtomicBool>,
    ) -> Result<Vec<GigaamVadSegment>, GigasttError> {
        let probs = self.speech_probabilities(samples, cancel)?;
        session::check_cancel(cancel)?;
        let result = segmentation::segments(&probs, samples.len()).map_err(inference_error);
        session::check_cancel(cancel)?;
        result
    }

    fn score(&self, samples: &[f32], cancel: Option<&AtomicBool>) -> Result<Scored, GigasttError> {
        validate_input(samples, cancel)?;
        let _request = acquire_request_slot(&self.request, cancel)?;
        let plan = windows(samples.len());
        let steps = plan.iter().map(|w| w.mel.div_ceil(SUBSAMPLING)).sum();
        let mut scored = Scored {
            probabilities: Vec::with_capacity(steps),
            #[cfg(test)]
            trace: Vec::new(),
        };
        for window in plan {
            session::check_cancel(cancel)?;
            let features = self
                .frontend
                .compute(&samples[window.first..window.last])
                .map_err(inference_error)?;
            session::check_cancel(cancel)?;
            let mel = window.mel;
            if features.grid.mel_frames() != mel {
                return Err(inference_error(anyhow::anyhow!(
                    "GigaAM VAD mel length mismatch"
                )));
            }
            #[cfg(test)]
            let captured_mel = features.values.clone();
            let logits = self.logits(features.values, mel, cancel)?;
            scored
                .probabilities
                .extend(logits.iter().map(|&x| 1.0 / (1.0 + (-x).exp())));
            #[cfg(test)]
            scored.trace.push(WindowTrace {
                window,
                mel: captured_mel,
                logits,
            });
        }
        session::check_cancel(cancel)?;
        Ok(scored)
    }

    fn logits(
        &self,
        values: Vec<f32>,
        mel: usize,
        cancel: Option<&AtomicBool>,
    ) -> Result<Vec<f32>, GigasttError> {
        let input = [
            session::f32_tensor(&[1, N_MELS, mel], values)?,
            session::i64_tensor(&[1], vec![mel as i64])?,
        ];
        let outputs = session::run_session(self.session.as_ref(), &input, cancel)?;
        let [output]: [_; 1] = outputs.try_into().map_err(|_| {
            inference_error(anyhow::anyhow!("GigaAM VAD expected one logits tensor"))
        })?;
        session::f32_output(output, &[1, mel.div_ceil(SUBSAMPLING)], "GigaAM VAD logits")
            .map_err(inference_error)
    }
}

#[cfg(all(test, not(miri)))]
#[path = "vad/tests/oracle.rs"]
pub(in crate::inference::v4) mod oracle;
#[cfg(test)]
mod tests;
