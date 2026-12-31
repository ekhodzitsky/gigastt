//! Compare each selected head against both reference lanes.
use super::*;

pub(super) fn token_ids(tokens: &[V4Token]) -> Vec<usize> {
    tokens.iter().map(|t| t.id).collect()
}
pub(super) fn frames(tokens: &[V4Token]) -> Vec<usize> {
    tokens.iter().map(|t| t.frame).collect()
}
pub(super) fn confidence(tokens: &[V4Token]) -> Vec<f64> {
    tokens.iter().map(|t| t.confidence).collect()
}
fn near_number(a: f64, b: &Value, tolerance: f64) -> bool {
    b.as_f64().is_some_and(|b| (a - b).abs() <= tolerance)
}
pub(super) fn close_list(a: &[f64], b: &Value, tolerance: f64) -> bool {
    b.as_array().is_some_and(|b| {
        a.len() == b.len() && a.iter().zip(b).all(|(&a, b)| near_number(a, b, tolerance))
    })
}
pub(super) fn expected_label(v: &Value, blank: usize) -> AnyResult<usize> {
    if v.is_null() { Ok(blank) } else { num(v) }
}
fn expected_prediction(v: &Value, blank: usize) -> AnyResult<Vec<[usize; 2]>> {
    array(v)?
        .iter()
        .map(|x| Ok([expected_label(&x["label"], blank)?, num(&x["local_frame"])?]))
        .collect()
}
fn expected_joint(v: &Value, blank: usize) -> AnyResult<Vec<[usize; 4]>> {
    array(v)?
        .iter()
        .map(|x| {
            Ok([
                num(&x["local_frame"])?,
                expected_label(&x["label"], blank)?,
                num(&x["repeat"])?,
                num(&x["valid_rows"])?,
            ])
        })
        .collect()
}

fn words_match(actual: &[Value], expected: &[Value], groups: &[Value]) -> bool {
    actual.len() == expected.len()
        && actual.len() == groups.len()
        && actual
            .iter()
            .zip(expected.iter().zip(groups))
            .all(|(a, (b, g))| {
                a["text"] == b["text"]
                    && a["text"] == g["text"]
                    && ["start", "end"]
                        .iter()
                        .all(|k| near_number(a[k].as_f64().unwrap_or(f64::NAN), &b[k], 1e-9))
                    && near_number(
                        a["confidence"].as_f64().unwrap_or(f64::NAN),
                        &g["confidence"],
                        0.001,
                    )
                    && a["speaker"].is_null()
            })
}

pub(super) struct HeadCheck<'a> {
    pub(super) name: &'static str,
    pub(super) delta: &'a V4StreamingDelta,
    pub(super) state: &'a HeadState,
    pub(super) blank: usize,
}

impl HeadCheck<'_> {
    fn state_metadata(&self) -> Value {
        let state = self.state;
        let (previous, offset) = match &state.decoder {
            StreamDecoder::Rnnt(g) => ((g.label != self.blank).then_some(g.label), g.frame_offset),
            StreamDecoder::Ctc(c) => (c.previous, c.frame_offset),
        };
        let mut result = json!({
            "previous":previous, "frame_offset":offset, "tokens":token_ids(&state.tokens),
            "frames":frames(&state.tokens), "published":state.published, "published_words":state.published_words,
        });
        if let StreamDecoder::Rnnt(g) = &state.decoder {
            result["prediction_some"] = json!(g.prediction.is_some());
        }
        result
    }

    fn state_matches(&self, actual: &Value, after: &Value) -> bool {
        [
            "previous",
            "frame_offset",
            "tokens",
            "frames",
            "published",
            "published_words",
        ]
        .iter()
        .all(|&key| actual[key] == after[key])
            && match &self.state.decoder {
                StreamDecoder::Rnnt(g) => {
                    g.prediction.is_none() == after["state"]["prediction"].is_null()
                }
                StreamDecoder::Ctc(_) => true,
            }
    }

    fn trajectory(&self, actual: &Value, probs: &[f64], expected: &Value) -> AnyResult<bool> {
        let delta = self.delta;
        let tokens_match = || {
            expected["tokens"] == actual["tokens"]
                && expected["absolute_frames"] == actual["frames"]
                && close_list(probs, &expected["confidence"], 0.001)
        };
        Ok(match &self.state.decoder {
            StreamDecoder::Rnnt(_) => {
                let trace = &delta.trace;
                tokens_match()
                    && trace.predictor_inputs
                        == expected_prediction(&expected["predictor_inputs"], self.blank)?
                    && trace.joint_inputs == expected_joint(&expected["joint_inputs"], self.blank)?
                    && expected["predictor_calls"] == json!(trace.predictor_inputs.len())
                    && expected["joiner_calls"] == json!(trace.joint_inputs.len())
            }
            StreamDecoder::Ctc(ctc) => {
                expected["labels"] == json!(delta.ctc_labels)
                    && tokens_match()
                    && expected["prev_after"] == json!(ctc.previous)
                    && expected["head_calls"] == json!(usize::from(!delta.ctc_log_probs.is_empty()))
            }
        })
    }

    pub(super) fn evaluate(&self, a: &mut Archive, metadata: &Value) -> AnyResult<Value> {
        let name = self.name;
        let delta = self.delta;
        let probs = confidence(&delta.tokens);
        let words = delta.words.iter().map(|w| json!({
            "text":w.word,"start":w.start,"end":w.end,"confidence":w.confidence,"speaker":w.speaker
        })).collect::<Vec<_>>();
        let mut result = json!({
            "text":delta.text,"words":words,"tokens":token_ids(&delta.tokens),"frames":frames(&delta.tokens),
            "confidence":probs,"state":self.state_metadata()
        });
        let key = match &self.state.decoder {
            StreamDecoder::Rnnt(_) => "raw_trajectory",
            StreamDecoder::Ctc(_) => "ctc_raw_trajectory",
        };
        for lane in ["pt", "ort"] {
            let out = &metadata[lane]["result"][name];
            let groups = array(&a.index["published_word_confidence_groups"][lane][name])?;
            let expected = array(&out["words"])?;
            let ok = words_match(&words, expected, groups);
            a.check(
                &format!("{lane}_{name}_publication"),
                out["text"] == delta.text && ok,
            );
            let replay = &metadata[lane]["replay"][name];
            a.check(
                &format!("{lane}_{name}_{key}"),
                self.trajectory(&result, &probs, replay)?,
            );
            let after = &metadata[lane]["after"]["heads"][name];
            a.check(
                &format!("{lane}_{name}_state"),
                self.state_matches(&result["state"], after),
            );
        }
        self.check_arrays(a, &mut result)?;
        Ok(result)
    }

    fn check_arrays(&self, a: &mut Archive, result: &mut Value) -> AnyResult<()> {
        let delta = self.delta;
        match &self.state.decoder {
            StreamDecoder::Rnnt(g) => {
                self.check_trace(a)?;
                self.check_hidden(a, g)?;
                result["predictor_inputs"] = json!(delta.trace.predictor_inputs);
                result["joint_inputs"] = json!(delta.trace.joint_inputs);
            }
            StreamDecoder::Ctc(_) => {
                if !delta.ctc_log_probs.is_empty() {
                    let classes = if self.name == "raw" { 61 } else { 146 };
                    let shape = [1, delta.ctc_labels.len(), classes];
                    a.compare(
                        &format!("{}_log_probs", self.name),
                        &shape,
                        &delta.ctc_log_probs,
                    )?;
                }
                result["labels"] = json!(delta.ctc_labels);
            }
        }
        Ok(())
    }

    fn check_trace(&self, a: &mut Archive) -> AnyResult<()> {
        let name = self.name;
        let trace = &self.delta.trace;
        let predictions = trace.prediction.as_chunks::<320>().0.iter();
        let states = trace
            .h
            .as_chunks::<320>()
            .0
            .iter()
            .zip(trace.c.as_chunks::<320>().0);
        for (i, (pred, (h, c))) in predictions.zip(states).enumerate() {
            for (key, values) in [("prediction", pred), ("h", h), ("c", c)] {
                a.compare(&format!("{name}_p{}_{key}", i + 1), &[1, 1, 320], values)?;
            }
        }
        let classes = self.blank + 1;
        ensure!(
            trace.log_probs.len() == trace.joint_inputs.len() * 8 * classes,
            "complete native W8 trace size"
        );
        for (i, logp) in trace.log_probs.chunks_exact(8 * classes).enumerate() {
            a.compare(
                &format!("{name}_j{}_log_probs", i + 1),
                &[1, 8, 1, classes],
                logp,
            )?;
        }
        Ok(())
    }

    fn check_hidden(&self, a: &mut Archive, g: &GreedyState) -> AnyResult<()> {
        let name = self.name;
        for (key, values) in [("hidden_h", &g.h), ("hidden_c", &g.c)] {
            a.seed(&format!("{name}_state_{key}"), &[1, 1, 320], values)?;
        }
        if let Some(p) = &g.prediction {
            for (key, values) in [
                ("prediction", &p.values),
                ("next_h", &p.h),
                ("next_c", &p.c),
            ] {
                a.compare(&format!("{name}_state_{key}"), &[1, 1, 320], values)?;
            }
        }
        Ok(())
    }
}
