//! Shared RNNT transcript and trace comparisons for both full-context profiles.
use super::{V4Transcription, write_floats};
use crate::inference::v4::engine::tests::word_report;
use anyhow::Result;
use serde_json::{Value, json};
use std::path::Path;

pub(in super::super) struct HeadReport<'a> {
    pub actual: &'a V4Transcription,
    pub probs: Vec<f64>,
    pub aggregate: Option<f32>,
    pub pass: bool,
    pub checks: serde_json::Map<String, Value>,
    ids: Vec<usize>,
    frames: Vec<usize>,
    words: Vec<Value>,
    arrays: serde_json::Map<String, Value>,
}

impl<'a> HeadReport<'a> {
    pub fn new(actual: &'a V4Transcription) -> Self {
        let frames = actual.tokens.iter().map(|t| t.frame).collect::<Vec<_>>();
        let (words, aggregate) = word_report(actual, &frames);
        Self {
            actual,
            frames,
            words,
            aggregate,
            ids: actual.tokens.iter().map(|t| t.id).collect(),
            probs: actual.tokens.iter().map(|t| t.confidence).collect(),
            checks: Default::default(),
            arrays: Default::default(),
            pass: true,
        }
    }
    pub fn valid_intervals(&self) -> bool {
        self.actual.words.iter().all(|w| {
            w.speaker.is_none()
                && w.start >= 0.0
                && w.end >= w.start
                && w.end <= self.actual.duration_s + 1e-9
        })
    }
    pub fn exact_tokens(&self, reference: &Value) -> bool {
        reference["text"] == self.actual.text
            && reference["tokens"] == json!(self.ids)
            && reference["token_frames"] == json!(self.frames)
    }
    pub fn exact_counts(&self, reference: &Value) -> bool {
        let trace = &self.actual.trace;
        reference["predictor_calls"] == json!(trace.predictor_inputs.len())
            && reference["joiner_calls"] == json!(trace.joint_inputs.len())
            && reference["joint_scored_rows"] == json!(trace.joint_inputs.len() * 8)
    }
    pub fn exact_trace(&self, reference: &Value) -> bool {
        let trace = &self.actual.trace;
        self.exact_tokens(reference)
            && reference["predictor_inputs"] == json!(trace.predictor_inputs)
            && reference["joint_inputs"] == json!(trace.joint_inputs)
            && self.exact_counts(reference)
            && reference["valid_joint_rows"]
                == json!(trace.joint_inputs.iter().map(|r| r[3]).sum::<usize>())
    }

    pub fn words_match(&self, expected: &[Value], with_confidence: bool) -> bool {
        expected.len() == self.words.len()
            && expected.iter().zip(&self.words).all(|(e, a)| {
                let close = |key: &str, tolerance| {
                    e[key]
                        .as_f64()
                        .zip(a[key].as_f64())
                        .is_some_and(|(e, a)| (e - a).abs() <= tolerance)
                };
                e["text"] == a["text"]
                    && (!with_confidence || e["token_indices"] == a["token_indices"])
                    && close("start", 1e-9)
                    && close("end", 1e-9)
                    && (!with_confidence || close("confidence", 0.001))
            })
    }
    pub fn traces(
        &mut self,
        dir: &Path,
        metrics: impl Fn(&str, &str, &[f32]) -> Result<Value>,
    ) -> Result<()> {
        let trace = &self.actual.trace;
        for (name, data) in [
            ("prediction", &trace.prediction),
            ("h", &trace.h),
            ("c", &trace.c),
            ("log_probs", &trace.log_probs),
        ] {
            let array = write_floats(&dir.join(format!("{name}.f32le")), data)?;
            self.arrays.insert(name.into(), array);
            for lane in ["author", "split"] {
                let check = metrics(lane, name, data)?;
                self.pass &= check["pass"] == true;
                self.checks.insert(format!("{lane}_{name}"), check);
            }
        }
        Ok(())
    }

    pub fn summary(self, metadata: Value) -> Value {
        let trace = &self.actual.trace;
        let mut summary = json!({
            "pass":self.pass,"text":self.actual.text,"tokens":self.ids,"token_frames":self.frames,
            "confidence":self.probs,"words":self.words,"duration_s":self.actual.duration_s,
            "aggregate_confidence":self.aggregate,"predictor_inputs":trace.predictor_inputs,
            "joint_inputs":trace.joint_inputs,"predictor_calls":trace.predictor_inputs.len(),
            "joiner_calls":trace.joint_inputs.len(),"joint_scored_rows":trace.joint_inputs.len()*8,
            "valid_joint_rows":trace.joint_inputs.iter().map(|r|r[3]).sum::<usize>(),
            "checks":self.checks,"arrays":self.arrays
        });
        if let (Value::Object(summary), Value::Object(metadata)) = (&mut summary, metadata) {
            summary.extend(metadata);
        }
        summary
    }
}
