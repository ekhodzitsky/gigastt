//! Predictor-state probe for long-form window seams (model-gated, `#[ignore]`).
//!
//! Decodes the *same* encoded window three ways so the RNN-T prediction
//! network's contribution is isolated from encoder context:
//!
//! - `cold`: the production path (decode every frame from a fresh state);
//! - `cold_from_cut`: fresh state, decode only frames at or after the seam;
//! - `warm_from_cut`: state warmed by the preceding window's labels before the
//!   seam, decode only frames at or after the seam (no label replay).
//!
//! ```sh
//! GIGASTT_PROBE_AUDIO=/path/long_example.wav cargo test --release -p gigastt-core --lib \
//!   predictor_probe -- --ignored --nocapture --test-threads=1
//! ```

use super::*;
use crate::inference::decode::{self, TokenInfo};
use crate::inference::token_format::TokenFormatter;
use crate::inference::{PRED_HIDDEN, SECONDS_PER_FRAME};
use crate::model::ModelVariant;
use crate::runtime::tensor::{Shape, Tensor, TensorData, TensorDataView};

const ENC_DIM: usize = 768;
const FRAME_SAMPLES: usize = HOP_LENGTH * ENCODER_SUBSAMPLING;

struct Encoded {
    data: Vec<f32>,
    len: usize,
    frame_offset: usize,
}

impl Encoded {
    fn window(
        engine: &Engine,
        triplet: &mut SessionTriplet,
        samples: &[f32],
        span: (f64, f64),
    ) -> Self {
        let start = (span.0 * 16000.).round() as usize;
        let end = ((span.1 * 16000.).round() as usize).min(samples.len());
        let (features, frames) = engine.features.compute(&samples[start..end]);
        let outputs = author_oracle::encoder_output(triplet, &features, frames);
        let len = match outputs[1].view().data() {
            TensorDataView::I32(v) => v[0] as usize,
            TensorDataView::I64(v) => v[0] as usize,
            _ => panic!("unexpected encoder length tensor"),
        };
        let data = outputs[0].view().data().as_f32().unwrap().to_vec();
        Self {
            data,
            len,
            frame_offset: start / FRAME_SAMPLES,
        }
    }

    fn suffix(&self, f0: usize) -> Tensor {
        let new_len = self.len - f0;
        let mut sliced = vec![0f32; ENC_DIM * new_len];
        for ch in 0..ENC_DIM {
            sliced[ch * new_len..(ch + 1) * new_len]
                .copy_from_slice(&self.data[ch * self.len + f0..ch * self.len + self.len]);
        }
        Tensor::new_checked(
            Shape::new(vec![1, ENC_DIM, new_len]),
            TensorData::F32(sliced),
        )
    }
}

struct Probe<'a> {
    engine: &'a Engine,
    triplet: &'a mut SessionTriplet,
    variant: ModelVariant,
}

impl Probe<'_> {
    /// Decode frames `[f0, len)` from the supplied predictor state, with absolute word times.
    fn decode_from(
        &self,
        enc: &Encoded,
        f0: usize,
        mut state: DecoderState,
    ) -> (Vec<TokenInfo>, Vec<WordInfo>) {
        let tensor = enc.suffix(f0);
        let tokenizer = &self.engine.tokenizer;
        let result = decode::greedy_decode(
            super::super::infer::rnnt_sessions(self.triplet).unwrap(),
            (&tensor.view(), enc.len - f0),
            &mut state,
            decode::GreedyOptions {
                blank_id: tokenizer.blank_id(),
                biaser: None,
                abort: None,
            },
        )
        .unwrap();
        let mut tokens = result.tokens;
        for token in &mut tokens {
            token.frame_index += f0;
        }
        let words = TokenFormatter::tokens_to_words(tokenizer, &tokens, enc.frame_offset);
        (tokens, words)
    }

    fn run(&mut self, source: &[f32], case: &Case) {
        let samples = shifted(source, case.shift_s);
        let prev = Encoded::window(self.engine, self.triplet, &samples, case.prev);
        let cold = || DecoderState::new(self.engine.tokenizer.blank_id());
        let (tokens, words) = self.decode_from(&prev, 0, cold());
        let cut = (case.cut / SECONDS_PER_FRAME).round() as usize;
        let labels: Vec<_> = tokens
            .iter()
            .filter(|t| t.frame_index + prev.frame_offset < cut)
            .map(|t| t.token_id)
            .collect();
        let next = Encoded::window(self.engine, self.triplet, &samples, case.next);
        let f0 = cut - next.frame_offset;
        let warm = || warm_state(self.engine, self.triplet, &labels);
        let outputs = [
            words,
            self.decode_from(&next, 0, cold()).1,
            self.decode_from(&next, f0, cold()).1,
            self.decode_from(&next, f0, warm()).1,
            self.decode_from(&next, 0, warm()).1,
        ];
        self.report(case, &labels, &outputs);
    }

    fn report(&self, case: &Case, labels: &[usize], outputs: &[Vec<WordInfo>; 5]) {
        let prefix = self.engine.tokenizer.decode(labels);
        let tail = prefix
            .chars()
            .rev()
            .take(40)
            .collect::<String>()
            .chars()
            .rev()
            .collect::<String>();
        println!(
            "== {:?} {} prev={:?} next={:?} cut={} labels={} prefix_tail={:?}",
            self.variant,
            case.name,
            case.prev,
            case.next,
            case.cut,
            labels.len(),
            tail
        );
        let names = [
            "prev_window",
            "cold",
            "cold_from_cut",
            "warm_from_cut",
            "warm_replay",
        ];
        for (name, words) in names.iter().zip(outputs) {
            println!("  {name:13} : {}", hits(words, case.shift_s, case.target));
        }
        for (name, words) in names.iter().zip(outputs).skip(1).take(3) {
            let text = words
                .iter()
                .map(|x| x.word.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            println!("  text {name:13} : {text}");
        }
    }
}

/// The predictor state after emitting exactly `labels`, as the greedy loop
/// would leave it: `h`/`c` have consumed every label but the last, which is
/// `prev_token`.
fn warm_state(engine: &Engine, triplet: &SessionTriplet, labels: &[usize]) -> DecoderState {
    let decoder = triplet.decoder.as_deref().unwrap();
    let mut state = DecoderState::new(engine.tokenizer.blank_id());
    for &label in labels {
        let inputs = vec![
            Tensor::new_checked(
                Shape::new(vec![1, 1]),
                TensorData::I64(vec![state.prev_token]),
            ),
            Tensor::new_checked(
                Shape::new(vec![1, 1, PRED_HIDDEN]),
                TensorData::F32(state.h.clone()),
            ),
            Tensor::new_checked(
                Shape::new(vec![1, 1, PRED_HIDDEN]),
                TensorData::F32(state.c.clone()),
            ),
        ];
        let out = decoder.run(&inputs).unwrap();
        state
            .h
            .copy_from_slice(out[1].view().data().as_f32().unwrap());
        state
            .c
            .copy_from_slice(out[2].view().data().as_f32().unwrap());
        state.prev_token = label as i64;
    }
    state
}

struct Case {
    name: &'static str,
    shift_s: f64,
    prev: (f64, f64),
    next: (f64, f64),
    cut: f64,
    /// Target span in original (unshifted) time.
    target: (f64, f64),
}

fn hits(words: &[WordInfo], shift: f64, target: (f64, f64)) -> String {
    words
        .iter()
        .filter(|w| w.start - shift < target.1 + 0.05 && w.end - shift > target.0 - 0.05)
        .map(|w| {
            format!(
                "{}@{:.2}-{:.2}({:.2})",
                w.word,
                w.start - shift,
                w.end - shift,
                w.confidence
            )
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn cases() -> [Case; 7] {
    let case = |name, shift_s, (prev, next, cut), target| Case {
        name,
        shift_s,
        prev,
        next,
        cut,
        target,
    };
    let first = ((0., 24.), (22., 46.), 23.);
    let middle = ((22., 46.), (44., 68.), 45.);
    let last = ((44., 68.), (66., 71.25), 67.);
    let delayed = ((44., 68.), (66., 74.25), 67.);
    [
        case("temnu@3", 3., first, (21.52, 21.84)),
        case("pozlash@0", 0., first, (23.44, 24.16)),
        case("pozlash@3", 3., first, (23.44, 24.16)),
        case("raskayanya@0", 0., middle, (64.08, 65.0)),
        case("raskayanya@3", 3., delayed, (64.08, 65.0)),
        case("slozhi@0", 0., last, (68.36, 68.8)),
        case("slozhi@3", 3., delayed, (68.36, 68.8)),
    ]
}

fn source_audio() -> Option<Vec<f32>> {
    // Coverage sweeps lack the recording. Skip loudly in that case.
    let Ok(audio) = std::env::var("GIGASTT_PROBE_AUDIO") else {
        eprintln!("skipping: set GIGASTT_PROBE_AUDIO to the official long_example.wav");
        return None;
    };
    Some(crate::inference::audio::decode_audio_file(&audio).unwrap())
}

fn shifted(source: &[f32], shift_s: f64) -> Vec<f32> {
    let mut samples = vec![0f32; (shift_s * 16000.) as usize];
    samples.extend_from_slice(source);
    samples
}

fn probe_engine(variant: ModelVariant) -> Engine {
    Engine::load_with_pools_threads_variant(
        &crate::model::default_model_dir(),
        Some(variant),
        1,
        1,
        0,
        4,
    )
    .unwrap()
}

#[test]
#[ignore = "requires the GigaAM model and GIGASTT_PROBE_AUDIO"]
fn predictor_probe() {
    let Some(source) = source_audio() else {
        return;
    };
    let cases = cases();
    for variant in [ModelVariant::Rnnt, ModelVariant::E2eRnnt] {
        let engine = probe_engine(variant);
        let mut guard = engine.pool.checkout_blocking().unwrap();
        let mut probe = Probe {
            engine: &engine,
            triplet: &mut guard,
            variant,
        };
        for case in &cases {
            probe.run(&source, case);
        }
    }
}

/// Full-context control: one encoder run over the whole (shifted) recording,
/// no windows at all, so the same spans are read with every second of context
/// the file has.
#[test]
#[ignore = "requires the GigaAM model and GIGASTT_PROBE_AUDIO"]
fn fullpass_probe() {
    let Some(source) = source_audio() else {
        return;
    };
    let targets = [
        ("temnu", (21.52, 21.84)),
        ("pozlash", (23.44, 24.16)),
        ("raskayanya", (64.08, 65.0)),
        ("slozhi", (68.36, 68.8)),
    ];
    for variant in [
        ModelVariant::Rnnt,
        ModelVariant::E2eRnnt,
        ModelVariant::MlCtc,
    ] {
        let engine = probe_engine(variant);
        let mut guard = engine.pool.checkout_blocking().unwrap();
        for shift_s in [0.0, 3.0, 22.0] {
            let buf = shifted(&source, shift_s);
            let (features, num_frames) = engine.features.compute(&buf);
            let mut state = DecoderState::new(engine.tokenizer.blank_id());
            let window = InferenceWindow {
                features: &features,
                num_frames,
                ..Default::default()
            };
            let (words, _) = engine
                .run_inference(&mut guard, &mut state, window)
                .unwrap();
            println!(
                "== {variant:?} shift={shift_s} fullpass words={}",
                words.len()
            );
            for (name, target) in targets {
                println!("  {name:11}: {}", hits(&words, shift_s, target));
            }
        }
    }
}
