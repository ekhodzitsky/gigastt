//! Exact batch-one author windowed greedy schedule for verified v4 RNNT.

use anyhow::{Context, Result as AnyResult, anyhow, ensure};
use std::sync::atomic::{AtomicBool, Ordering};

use super::{LanguageHint, V4FrameGrid, V4Token, inference_error};
use crate::error::GigasttError;
use crate::inference::N_MELS;
use crate::model::{TranscriptStyle, V4_RNNT_SPLIT_ABI, multilingual_v2_abi};
use crate::runtime::{RuntimeSession, Shape, Tensor, TensorData};

pub(super) const CHANNELS: usize = 768;
const MULTILINGUAL_CHANNELS: usize = 1024;
const HIDDEN: usize = 320;
const BLANK: usize = V4_RNNT_SPLIT_ABI.blank_id;
const CLASSES: usize = BLANK + 1;
const WINDOW: usize = 8;
const MAX_SYMBOLS: usize = V4_RNNT_SPLIT_ABI.max_symbols_per_step;

pub(in crate::inference::v4) fn check_cancel(
    cancel: Option<&AtomicBool>,
) -> Result<(), GigasttError> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        Err(GigasttError::Cancelled)
    } else {
        Ok(())
    }
}

pub(in crate::inference::v4) fn run_session(
    session: &dyn RuntimeSession,
    inputs: &[Tensor],
    cancel: Option<&AtomicBool>,
) -> Result<Vec<Tensor>, GigasttError> {
    check_cancel(cancel)?;
    let result = session.run(inputs);
    check_cancel(cancel)?;
    result.map_err(Into::into)
}

pub(in crate::inference::v4) fn f32_tensor(
    shape: &[usize],
    data: Vec<f32>,
) -> Result<Tensor, GigasttError> {
    Ok(Tensor::new(
        Shape::new(shape.to_vec()),
        TensorData::F32(data),
    )?)
}
pub(in crate::inference::v4) fn i64_tensor(
    shape: &[usize],
    data: Vec<i64>,
) -> Result<Tensor, GigasttError> {
    Ok(Tensor::new(
        Shape::new(shape.to_vec()),
        TensorData::I64(data),
    )?)
}
pub(in crate::inference::v4) fn f32_output(
    tensor: Tensor,
    shape: &[usize],
    label: &str,
) -> AnyResult<Vec<f32>> {
    ensure!(tensor.shape().dims() == shape, "unexpected {label} shape");
    let TensorData::F32(data) = tensor.into_data() else {
        anyhow::bail!("unexpected {label} element type");
    };
    ensure!(data.iter().all(|v| v.is_finite()), "non-finite {label}");
    Ok(data)
}

pub(in crate::inference::v4) struct Encoded {
    pub(in crate::inference::v4) data: Vec<f32>,
    pub(in crate::inference::v4) physical: usize,
    pub(in crate::inference::v4) valid: usize,
    pub(in crate::inference::v4) channels: usize,
}
impl Encoded {
    #[cfg(test)]
    pub(in crate::inference::v4) fn from_outputs(
        outputs: Vec<Tensor>,
        grid: &V4FrameGrid,
    ) -> AnyResult<Self> {
        Self::from_profile_outputs(outputs, grid, CHANNELS)
    }

    fn from_profile_outputs(
        outputs: Vec<Tensor>,
        grid: &V4FrameGrid,
        channels: usize,
    ) -> AnyResult<Self> {
        let [values, length]: [Tensor; 2] = outputs
            .try_into()
            .map_err(|_| anyhow!("expected two v4 encoder outputs"))?;
        let physical = grid.encoder_frames();
        let data = f32_output(values, &[1, channels, physical], "v4 encoder")?;
        ensure!(
            length.shape().dims() == [1],
            "unexpected v4 encoded length shape"
        );
        let TensorData::I64(length) = length.into_data() else {
            anyhow::bail!("unexpected v4 encoded length type");
        };
        let valid = usize::try_from(length[0]).context("negative v4 encoded length")?;
        ensure!(
            valid == grid.valid_encoder_frames() && 0 < valid && valid <= physical,
            "v4 encoded valid length mismatch"
        );
        Ok(Self {
            data,
            physical,
            valid,
            channels,
        })
    }
    /// Streaming uses a valid-sliced block before gathering W8.
    pub(in crate::inference::v4) fn valid_prefix(mut self) -> Self {
        if self.physical != self.valid {
            self.data = self
                .data
                .chunks_exact(self.physical)
                .flat_map(|channel| channel[..self.valid].iter().copied())
                .collect();
            self.physical = self.valid;
        }
        self
    }
    fn window(&self, pos: usize) -> Result<Tensor, GigasttError> {
        // The upstream gather clamps to the physical final frame, not the
        // valid final frame. The
        // valid prefix is applied only when searching the joiner outputs.
        let mut values = Vec::with_capacity(self.channels * WINDOW);
        for channel in self.data.chunks_exact(self.physical) {
            for offset in 0..WINDOW {
                values.push(channel[(pos + offset).min(self.physical - 1)]);
            }
        }
        f32_tensor(&[1, self.channels, WINDOW], values)
    }
}

pub(in crate::inference::v4) fn encode_features(
    session: &dyn RuntimeSession,
    values: Vec<f32>,
    grid: &V4FrameGrid,
    cancel: Option<&AtomicBool>,
) -> Result<Encoded, GigasttError> {
    Encoder::Bilingual(session).run(values, grid, cancel)
}

pub(super) enum Encoder<'a> {
    Bilingual(&'a dyn RuntimeSession),
    Multilingual(&'a dyn RuntimeSession, LanguageHint),
}

impl Encoder<'_> {
    pub(super) fn run(
        self,
        values: Vec<f32>,
        grid: &V4FrameGrid,
        cancel: Option<&AtomicBool>,
    ) -> Result<Encoded, GigasttError> {
        let mel = grid.mel_frames();
        if values.len() != N_MELS * mel || values.iter().any(|x| !x.is_finite()) {
            return Err(inference_error(anyhow!("invalid v4 mel tensor")));
        }
        let length =
            i64::try_from(grid.valid_mel_frames()).map_err(|err| inference_error(err.into()))?;
        let mel = f32_tensor(&[1, N_MELS, mel], values)?;
        let length = i64_tensor(&[1], vec![length])?;
        let (outputs, channels) = match self {
            Self::Bilingual(session) => (run_session(session, &[mel, length], cancel)?, CHANNELS),
            Self::Multilingual(session, language) => {
                let vector = f32_tensor(&[1, 32], Vec::from(language.as_vector()))?;
                (
                    run_session(session, &[mel, length, vector], cancel)?,
                    MULTILINGUAL_CHANNELS,
                )
            }
        };
        Encoded::from_profile_outputs(outputs, grid, channels).map_err(inference_error)
    }
}

pub(in crate::inference::v4) struct Prediction {
    pub(in crate::inference::v4) values: Vec<f32>,
    pub(in crate::inference::v4) h: Vec<f32>,
    pub(in crate::inference::v4) c: Vec<f32>,
}

#[cfg(test)]
#[derive(Debug, Default, Clone)]
pub(in crate::inference::v4) struct Trace {
    pub predictor_inputs: Vec<[usize; 2]>,
    pub joint_inputs: Vec<[usize; 4]>,
    pub prediction: Vec<f32>,
    pub h: Vec<f32>,
    pub c: Vec<f32>,
    pub log_probs: Vec<f32>,
}

#[derive(Default)]
pub(in crate::inference::v4) struct Trajectory {
    pub tokens: Vec<V4Token>,
    #[cfg(test)]
    pub trace: Trace,
}

fn predictor(
    session: &dyn RuntimeSession,
    state: &GreedyState,
    cancel: Option<&AtomicBool>,
) -> Result<Prediction, GigasttError> {
    let label = i64::try_from(state.label).map_err(|err| inference_error(err.into()))?;
    let inputs = [
        i64_tensor(&[1, 1], vec![label])?,
        f32_tensor(&[1, 1, HIDDEN], state.h.clone())?,
        f32_tensor(&[1, 1, HIDDEN], state.c.clone())?,
    ];
    let outputs = run_session(session, &inputs, cancel)?;
    let [pred, h, c]: [Tensor; 3] = outputs
        .try_into()
        .map_err(|_| inference_error(anyhow!("expected three v4 predictor outputs")))?;
    Ok(Prediction {
        values: f32_output(pred, &[1, 1, HIDDEN], "v4 prediction").map_err(inference_error)?,
        h: f32_output(h, &[1, 1, HIDDEN], "v4 predictor hidden state").map_err(inference_error)?,
        c: f32_output(c, &[1, 1, HIDDEN], "v4 predictor cell state").map_err(inference_error)?,
    })
}

pub(in crate::inference::v4) fn argmax_first(row: &[f32]) -> usize {
    // Only validated, finite, nonempty log-softmax rows reach here. Strict
    // comparison retains the first index on an equal score (author argmax).
    let mut best = 0;
    for (index, &value) in row.iter().enumerate().skip(1) {
        if value > row[best] {
            best = index;
        }
    }
    best
}

/// The prediction cache is deliberately carried across blank-only blocks.
pub(in crate::inference::v4) struct GreedyState {
    pub(in crate::inference::v4) label: usize,
    pub(in crate::inference::v4) h: Vec<f32>,
    pub(in crate::inference::v4) c: Vec<f32>,
    pub(in crate::inference::v4) prediction: Option<Prediction>,
    pub(in crate::inference::v4) frame_offset: usize,
}
impl Default for GreedyState {
    fn default() -> Self {
        // Fresh author prediction uses a zero embedding. The exact qualified
        // ONNX decoder's blank embedding row is zero.
        Self::new(BLANK)
    }
}
impl GreedyState {
    fn commit(&mut self, token: usize) -> Result<(), GigasttError> {
        self.label = token;
        let prediction = self
            .prediction
            .take()
            .ok_or_else(|| inference_error(anyhow!("missing v4 committed prediction")))?;
        self.h = prediction.h;
        self.c = prediction.c;
        Ok(())
    }

    pub(in crate::inference::v4) fn new(blank: usize) -> Self {
        Self {
            label: blank,
            h: vec![0.0; HIDDEN],
            c: vec![0.0; HIDDEN],
            prediction: None,
            frame_offset: 0,
        }
    }
}

pub(in crate::inference::v4) fn greedy(
    predict: &dyn RuntimeSession,
    join: &dyn RuntimeSession,
    encoded: &Encoded,
    cancel: Option<&AtomicBool>,
) -> Result<Trajectory, GigasttError> {
    greedy_block(predict, join, encoded, &mut GreedyState::default(), cancel)
}

pub(super) fn greedy_multilingual(
    predict: &dyn RuntimeSession,
    join: &dyn RuntimeSession,
    encoded: &Encoded,
    style: TranscriptStyle,
    cancel: Option<&AtomicBool>,
) -> Result<Trajectory, GigasttError> {
    let mut state = GreedyState::new(multilingual_v2_abi(style).blank_id);
    greedy_multilingual_block(predict, join, encoded, style, &mut state, cancel)
}

pub(in crate::inference::v4) fn greedy_multilingual_block(
    predict: &dyn RuntimeSession,
    join: &dyn RuntimeSession,
    encoded: &Encoded,
    style: TranscriptStyle,
    state: &mut GreedyState,
    cancel: Option<&AtomicBool>,
) -> Result<Trajectory, GigasttError> {
    match style {
        TranscriptStyle::Raw => greedy_profile::<2027, 3>(predict, join, encoded, state, cancel),
        TranscriptStyle::E2e => greedy_profile::<4027, 3>(predict, join, encoded, state, cancel),
    }
}

pub(in crate::inference::v4) fn greedy_block(
    predict: &dyn RuntimeSession,
    join: &dyn RuntimeSession,
    encoded: &Encoded,
    state: &mut GreedyState,
    cancel: Option<&AtomicBool>,
) -> Result<Trajectory, GigasttError> {
    greedy_profile::<CLASSES, MAX_SYMBOLS>(predict, join, encoded, state, cancel)
}

fn join_scores<const CLASSES: usize>(
    session: &dyn RuntimeSession,
    window: Tensor,
    prediction: &Prediction,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<f32>, GigasttError> {
    let input = f32_tensor(&[1, HIDDEN, 1], prediction.values.clone())?;
    let outputs = run_session(session, &[window, input], cancel)?;
    let [joint]: [Tensor; 1] = outputs
        .try_into()
        .map_err(|_| inference_error(anyhow!("expected one v4 joiner output")))?;
    f32_output(joint, &[1, WINDOW, 1, CLASSES], "v4 log-softmax").map_err(inference_error)
}

fn first_nonblank<const N: usize>(rows: &[[f32; N]]) -> AnyResult<Option<(usize, usize, f64)>> {
    for (delta, row) in rows.iter().enumerate() {
        let token = argmax_first(row);
        if token != N - 1 {
            let confidence = f64::from(row[token]).exp();
            ensure!(
                (0.0..=1.0).contains(&confidence),
                "invalid selected v4 log-softmax confidence"
            );
            return Ok(Some((delta, token, confidence)));
        }
    }
    Ok(None)
}

fn greedy_profile<const CLASSES: usize, const MAX_SYMBOLS: usize>(
    predict: &dyn RuntimeSession,
    join: &dyn RuntimeSession,
    encoded: &Encoded,
    state: &mut GreedyState,
    cancel: Option<&AtomicBool>,
) -> Result<Trajectory, GigasttError> {
    let cap = encoded.valid * (MAX_SYMBOLS + 1);
    let mut pos = 0;
    let mut repeat = 0;
    // Per-block counters; recurrent state, cached prediction and absolute offset remain session owned.
    let mut output = Trajectory::default();
    #[cfg(test)]
    let trace = &mut output.trace;
    let mut predictor_calls = 0;
    let mut joint_calls = 0;
    while pos < encoded.valid {
        check_cancel(cancel)?;
        let prediction = if let Some(cached) = &state.prediction {
            cached
        } else {
            if predictor_calls >= cap {
                return Err(inference_error(anyhow!("v4 predictor call cap exceeded")));
            }
            let p = predictor(predict, state, cancel)?;
            predictor_calls += 1;
            #[cfg(test)]
            {
                trace.predictor_inputs.push([state.label, pos]);
                trace.prediction.extend_from_slice(&p.values);
                trace.h.extend_from_slice(&p.h);
                trace.c.extend_from_slice(&p.c);
            }
            state.prediction.insert(p)
        };
        if joint_calls >= cap {
            return Err(inference_error(anyhow!("v4 joiner call cap exceeded")));
        }
        let logp = join_scores::<CLASSES>(join, encoded.window(pos)?, prediction, cancel)?;
        joint_calls += 1;
        let count = WINDOW.min(encoded.valid - pos);
        #[cfg(test)]
        {
            trace.joint_inputs.push([pos, state.label, repeat, count]);
            trace.log_probs.extend_from_slice(&logp);
        }
        let rows = &logp.as_chunks::<CLASSES>().0[..count];
        let Some((delta, token, confidence)) = first_nonblank(rows).map_err(inference_error)?
        else {
            pos += count;
            repeat = 0;
            continue;
        };
        pos += delta;
        repeat = if delta == 0 { repeat + 1 } else { 1 };
        output.tokens.push(V4Token {
            id: token,
            frame: state.frame_offset + pos,
            confidence,
        });
        state.commit(token)?;
        if repeat >= MAX_SYMBOLS {
            pos += 1;
            repeat = 0;
        }
    }
    check_cancel(cancel)?;
    state.frame_offset += encoded.valid;
    Ok(output)
}
