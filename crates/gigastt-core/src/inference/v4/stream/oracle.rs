//! Opt-in frozen streaming differential test. Only private side-loaded assets.
use super::WordStartAttribution::AuthorAlignment;
use super::*;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    path::PathBuf,
};

fn num(v: &Value) -> AnyResult<usize> {
    Ok(usize::try_from(v.as_u64().context("missing integer")?)?)
}
fn string(v: &Value) -> AnyResult<&str> {
    v.as_str().context("missing string")
}
fn array(v: &Value) -> AnyResult<&Vec<Value>> {
    v.as_array().context("missing array")
}
fn hex_digest(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut result = String::with_capacity(2 * bytes.len());
    for byte in bytes {
        write!(&mut result, "{byte:02x}").expect("string write");
    }
    result
}
fn digest(bytes: &[u8]) -> String {
    hex_digest(Sha256::digest(bytes).as_slice())
}
fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn float_values(bytes: &[u8]) -> AnyResult<Vec<f32>> {
    let (chunks, remainder) = bytes.as_chunks::<4>();
    ensure!(remainder.is_empty(), "unaligned f32 data");
    let values = chunks
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect::<Vec<_>>();
    ensure!(values.iter().all(|v| v.is_finite()), "non-finite f32 data");
    Ok(values)
}
fn read_json(path: &Value, expected: &Value) -> AnyResult<Value> {
    let b = fs::read(string(path)?)?;
    ensure!(digest(&b) == string(expected)?, "JSON SHA mismatch");
    Ok(serde_json::from_slice(&b)?)
}
fn write_json(path: &Path, value: &Value) -> AnyResult<()> {
    fs::write(path, serde_json::to_vec_pretty(value)?)?;
    Ok(())
}
fn dims(v: &Value) -> AnyResult<Vec<usize>> {
    array(v)?.iter().map(num).collect()
}
fn metric(a: &[f32], b: &[f32], kind: &str) -> Value {
    if a.len() != b.len() {
        return json!({"pass":false,"actual":a.len(),"reference":b.len()});
    }
    let mut max = 0.0_f64;
    let mut sum = 0.0;
    let mut n = 0usize;
    let mut active_max = 0.0_f64;
    let mut active_sum = 0.0;
    let mut violations = 0;
    for (&a, &b) in a.iter().zip(b) {
        let diff = (f64::from(a) - f64::from(b)).abs();
        max = max.max(diff);
        sum += diff;
        if diff > 0.002 + 0.002 * f64::from(b).abs() {
            violations += 1;
        }
        if (f64::from(b) - f64::from(1.0e-9_f32.ln())).abs() > 0.05 {
            n += 1;
            active_sum += diff;
            active_max = active_max.max(diff);
        }
    }
    let mean = if a.is_empty() {
        0.0
    } else {
        sum / a.len() as f64
    };
    let active_mean = if n == 0 { 0.0 } else { active_sum / n as f64 };
    let exact = a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
    let pass = match kind {
        "exact" => exact,
        "mel" => max < 0.001 && active_max < 0.001 && active_mean < 0.00001,
        _ => violations == 0 && mean <= 0.001,
    };
    json!({"pass":pass,"count":a.len(),"max_abs":max,"mean_abs":mean,"bit_exact":exact,"active_count":n,"active_max":active_max,"active_mean":active_mean,"element_violations":violations})
}
struct Archive {
    raw: File,
    offset: u64,
    source: File,
    index: Value,
    arrays: BTreeMap<String, Value>,
    checks: BTreeMap<String, Value>,
    pass: bool,
    conditioned: bool,
}
impl Archive {
    fn new(path: &Path, index: Value, conditioned: bool) -> AnyResult<Self> {
        Ok(Self {
            raw: File::create_new(path)?,
            offset: 0,
            source: File::open(string(&index["npz_path"])?)?,
            index,
            arrays: BTreeMap::new(),
            checks: BTreeMap::new(),
            pass: true,
            conditioned,
        })
    }
    fn check(&mut self, key: &str, pass: bool) {
        self.pass &= pass;
        self.checks.insert(key.into(), json!({"pass":pass}));
    }
    fn compare(
        &mut self,
        key: &str,
        shape: &[usize],
        values: &[f32],
        kind: &str,
        cache_suffix: bool,
        zero_seed: bool,
    ) -> AnyResult<()> {
        ensure!(
            shape.iter().product::<usize>() == values.len(),
            "native archive shape mismatch: {key}"
        );
        let data = bytes(values);
        let size = data.len() as u64;
        self.raw.write_all(&data)?;
        self.arrays.insert(
            key.into(),
            json!({"offset":self.offset,"bytes":size,"shape":shape,"sha256":digest(&data)}),
        );
        self.offset += size;
        for lane in ["pt", "ort"] {
            if self.conditioned && lane == "pt" && key == "actual_graph_language_vector" {
                continue;
            }
            let ref_key = format!("{lane}__{key}");
            let reference = &self.index["arrays"][&ref_key];
            let mut check = if reference.is_null() {
                json!({"pass":zero_seed&&values.iter().all(|v|v.to_bits()==0),"reference_zero_seed":zero_seed,"reference_missing":true})
            } else {
                ensure!(reference["dtype"] == "float32", "wrong ref dtype");
                let mut raw = vec![0; num(&reference["bytes"])?];
                self.source.seek(SeekFrom::Start(
                    reference["offset"].as_u64().context("offset")?,
                ))?;
                self.source.read_exact(&mut raw)?;
                ensure!(
                    digest(&raw) == string(&reference["sha256"])?,
                    "raw range SHA mismatch"
                );
                let expected = float_values(&raw)?;
                let ref_shape = dims(&reference["shape"])?;
                let view = if ref_shape == shape {
                    Some(values)
                } else if lane == "pt"
                    && cache_suffix
                    && shape.len() == 3
                    && ref_shape.len() == 3
                    && shape[0] == 1
                    && ref_shape[0] == 1
                    && shape[2] == ref_shape[2]
                    && ref_shape[1] <= shape[1]
                {
                    Some(&values[(shape[1] - ref_shape[1]) * shape[2]..])
                } else {
                    None
                };
                view.map_or_else(
                    || json!({"pass":false,"actual_shape":shape,"reference_shape":ref_shape}),
                    |view| metric(view, &expected, kind),
                )
            };
            // Author's physical padded encoder tail never reaches decoder and
            // is descriptive only, exactly as the prior helper qualification.
            let descriptive = key == "encoded_physical" && (!self.conditioned || lane == "pt");
            if !descriptive {
                self.pass &= check["pass"] == true;
            } else {
                check["descriptive_only"] = json!(true);
            }
            self.checks.insert(ref_key, check);
        }
        Ok(())
    }
    fn tensor(&mut self, key: &str, tensor: &Tensor, suffix: bool) -> AnyResult<()> {
        self.compare(
            key,
            tensor.shape().dims(),
            tensor.view().data().as_f32().context("native cache type")?,
            "numeric",
            suffix,
            true,
        )
    }
}
fn token_ids(tokens: &[V4Token]) -> Vec<usize> {
    tokens.iter().map(|t| t.id).collect()
}
fn frames(tokens: &[V4Token]) -> Vec<usize> {
    tokens.iter().map(|t| t.frame).collect()
}
fn confidence(tokens: &[V4Token]) -> Vec<f64> {
    tokens.iter().map(|t| t.confidence).collect()
}
fn near_number(a: f64, b: &Value, tolerance: f64) -> bool {
    b.as_f64().is_some_and(|b| (a - b).abs() <= tolerance)
}
fn close_list(a: &[f64], b: &Value, tolerance: f64) -> bool {
    b.as_array().is_some_and(|b| {
        a.len() == b.len() && a.iter().zip(b).all(|(&a, b)| near_number(a, b, tolerance))
    })
}
fn expected_label(v: &Value, blank: usize) -> AnyResult<usize> {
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
fn check_head(
    archive: &mut Archive,
    name: &str,
    delta: &V4StreamingDelta,
    state: &HeadState,
    metadata: &Value,
    blank: usize,
) -> AnyResult<Value> {
    let ids = token_ids(&delta.tokens);
    let token_frames = frames(&delta.tokens);
    let probs = confidence(&delta.tokens);
    let words=delta.words.iter().map(|w|json!({"text":w.word,"start":w.start,"end":w.end,"confidence":w.confidence,"speaker":w.speaker})).collect::<Vec<_>>();
    let trace = &delta.trace;
    let state_metadata = json!({"previous":if state.greedy().label==blank{Value::Null}else{json!(state.greedy().label)},"frame_offset":state.greedy().frame_offset,"tokens":token_ids(&state.tokens),"frames":frames(&state.tokens),"published":state.published,"published_words":state.published_words,"prediction_some":state.greedy().prediction.is_some()});
    for lane in ["pt", "ort"] {
        let expected = &metadata[lane]["replay"][name];
        let out = &metadata[lane]["result"][name];
        let after = &metadata[lane]["after"]["heads"][name];
        let confidence_groups =
            array(&archive.index["published_word_confidence_groups"][lane][name])?;
        let w = array(&out["words"])?;
        let word_ok = w.len() == words.len()
            && w.len() == confidence_groups.len()
            && words
                .iter()
                .zip(w.iter().zip(confidence_groups))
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
                });
        archive.check(
            &format!("{lane}_{name}_publication"),
            out["text"] == delta.text && word_ok,
        );
        archive.check(
            &format!("{lane}_{name}_raw_trajectory"),
            expected["tokens"] == json!(ids)
                && expected["absolute_frames"] == json!(token_frames)
                && close_list(&probs, &expected["confidence"], 0.001)
                && trace.predictor_inputs
                    == expected_prediction(&expected["predictor_inputs"], blank)?
                && trace.joint_inputs == expected_joint(&expected["joint_inputs"], blank)?
                && expected["predictor_calls"] == json!(trace.predictor_inputs.len())
                && expected["joiner_calls"] == json!(trace.joint_inputs.len()),
        );
        archive.check(
            &format!("{lane}_{name}_state"),
            [
                "previous",
                "frame_offset",
                "tokens",
                "frames",
                "published",
                "published_words",
            ]
            .iter()
            .all(|&k| state_metadata[k] == after[k])
                && state.greedy().prediction.is_some() == !after["state"]["prediction"].is_null(),
        );
    }
    for (i, ((pred, h), c)) in trace
        .prediction
        .as_chunks::<320>()
        .0
        .iter()
        .zip(trace.h.as_chunks::<320>().0.iter())
        .zip(trace.c.as_chunks::<320>().0.iter())
        .enumerate()
    {
        for (key, values) in [("prediction", pred), ("h", h), ("c", c)] {
            archive.compare(
                &format!("{name}_p{}_{key}", i + 1),
                &[1, 1, 320],
                values,
                "numeric",
                false,
                false,
            )?;
        }
    }
    let classes = blank + 1;
    ensure!(
        trace.log_probs.len() == trace.joint_inputs.len() * 8 * classes,
        "complete native W8 trace size"
    );
    for (i, logp) in trace.log_probs.chunks_exact(8 * classes).enumerate() {
        archive.compare(
            &format!("{name}_j{}_log_probs", i + 1),
            &[1, 8, 1, classes],
            logp,
            "numeric",
            false,
            false,
        )?;
    }
    archive.compare(
        &format!("{name}_state_hidden_h"),
        &[1, 1, 320],
        &state.greedy().h,
        "numeric",
        false,
        true,
    )?;
    archive.compare(
        &format!("{name}_state_hidden_c"),
        &[1, 1, 320],
        &state.greedy().c,
        "numeric",
        false,
        true,
    )?;
    if let Some(p) = &state.greedy().prediction {
        for (key, values) in [
            ("prediction", &p.values),
            ("next_h", &p.h),
            ("next_c", &p.c),
        ] {
            archive.compare(
                &format!("{name}_state_{key}"),
                &[1, 1, 320],
                values,
                "numeric",
                false,
                false,
            )?;
        }
    }
    Ok(
        json!({"text":delta.text,"words":words,"tokens":ids,"frames":token_frames,"confidence":probs,"state":state_metadata,"predictor_inputs":trace.predictor_inputs,"joint_inputs":trace.joint_inputs}),
    )
}

fn check_ctc_head(
    archive: &mut Archive,
    name: &str,
    delta: &V4StreamingDelta,
    state: &HeadState,
    ctc: &CtcState,
    metadata: &Value,
) -> AnyResult<Value> {
    let ids = token_ids(&delta.tokens);
    let token_frames = frames(&delta.tokens);
    let probs = confidence(&delta.tokens);
    let words=delta.words.iter().map(|w|json!({"text":w.word,"start":w.start,"end":w.end,"confidence":w.confidence,"speaker":w.speaker})).collect::<Vec<_>>();
    let state_metadata = json!({"previous":ctc.previous,"frame_offset":ctc.frame_offset,"tokens":token_ids(&state.tokens),"frames":frames(&state.tokens),"published":state.published,"published_words":state.published_words});
    for lane in ["pt", "ort"] {
        let expected = &metadata[lane]["replay"][name];
        let out = &metadata[lane]["result"][name];
        let after = &metadata[lane]["after"]["heads"][name];
        let groups = array(&archive.index["published_word_confidence_groups"][lane][name])?;
        let w = array(&out["words"])?;
        archive.check(
            &format!("{lane}_{name}_publication"),
            out["text"] == delta.text
                && w.len() == words.len()
                && w.len() == groups.len()
                && words.iter().zip(w.iter().zip(groups)).all(|(a, (b, g))| {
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
                }),
        );
        archive.check(
            &format!("{lane}_{name}_ctc_raw_trajectory"),
            expected["labels"] == json!(delta.ctc_labels)
                && expected["tokens"] == json!(ids)
                && expected["absolute_frames"] == json!(token_frames)
                && close_list(&probs, &expected["confidence"], 0.001)
                && expected["prev_after"] == json!(ctc.previous)
                && expected["head_calls"] == json!(usize::from(!delta.ctc_log_probs.is_empty())),
        );
        archive.check(
            &format!("{lane}_{name}_state"),
            [
                "previous",
                "frame_offset",
                "tokens",
                "frames",
                "published",
                "published_words",
            ]
            .iter()
            .all(|k| state_metadata[k] == after[k]),
        );
    }
    if !delta.ctc_log_probs.is_empty() {
        let classes = if name == "raw" { 61 } else { 146 };
        archive.compare(
            &format!("{name}_log_probs"),
            &[1, delta.ctc_labels.len(), classes],
            &delta.ctc_log_probs,
            "numeric",
            false,
            false,
        )?;
    }
    Ok(
        json!({"text":delta.text,"words":words,"tokens":ids,"frames":token_frames,"confidence":probs,"state":state_metadata,"labels":delta.ctc_labels}),
    )
}

#[derive(Default)]
struct Counts {
    api: usize,
    feature: usize,
    front: usize,
    valid: usize,
    physical: usize,
    heads: usize,
    predict: usize,
    joint: usize,
    noop: usize,
    trace_bytes: u64,
    conditioned: bool,
}
impl Counts {
    fn record(&mut self, p: &V4StreamingPacket, bytes: u64) {
        self.api += 1;
        self.feature += usize::from(!p.trace.new_mel.is_empty());
        self.front += usize::from(p.trace.valid_encoded > 0);
        self.valid += p.trace.valid_encoded;
        self.physical += p.trace.physical_encoded;
        for h in [&p.e2e, &p.raw].into_iter().flatten() {
            self.heads += usize::from(p.trace.valid_encoded > 0);
            self.predict += h.trace.predictor_inputs.len();
            self.joint += h.trace.joint_inputs.len();
        }
        self.trace_bytes += bytes;
    }
    fn value(&self) -> Value {
        json!({"api":self.api,"preprocessor":self.feature,"frontend":self.front,"step":self.front,"valid_encoded":self.valid,"physical_encoded":self.physical,"head_groups":self.heads,"predictors":self.predict,"joiners":self.joint,"scored_rows":self.joint*8,"noops":self.noop,"trace_bytes":self.trace_bytes})
    }
    fn bound(&self) -> AnyResult<()> {
        if self.conditioned {
            ensure!(
                self.api <= 421
                    && self.front <= 187
                    && self.heads <= 374
                    && self.predict <= 12144
                    && self.joint <= 12144
                    && self.trace_bytes <= 3 * 1024 * 1024 * 1024,
                "frozen conditioned native call/trace cap exceeded"
            );
            return Ok(());
        }
        ensure!(
            self.api <= 1187
                && self.front <= 557
                && self.heads <= 1078
                && self.predict <= 91410
                && self.joint <= 91410
                && self.trace_bytes <= 8 * 1024 * 1024 * 1024,
            "frozen call/trace cap exceeded"
        );
        Ok(())
    }
}
struct PacketEvidence<'a> {
    pcm: &'a [f32],
    metadata: &'a Value,
    index: Value,
    physical: [usize; 7],
    cache_before: Option<String>,
}
fn evaluate_packet(
    session: &V4StreamingSession,
    packet: &V4StreamingPacket,
    out: &Path,
    counts: &mut Counts,
    evidence: PacketEvidence<'_>,
) -> AnyResult<Value> {
    let PacketEvidence {
        pcm,
        metadata,
        index,
        physical,
        cache_before,
    } = evidence;
    let state = session
        .state
        .as_ref()
        .context("missing native state after successful packet")?;
    let row = &metadata["row"];
    let trace = &packet.trace;
    let profile = session.engine.profile;
    let channels = profile.channels();
    let mut a = Archive::new(out, index, profile == StreamProfile::Multilingual)?;
    if let Some(hint) = session.hint {
        let vector = hint.as_vector();
        let hash = digest(&bytes(&vector));
        a.check(
            "conditioned_session_hint",
            metadata["ort"]["before"]["language"]["sha256"] == hash
                && metadata["ort"]["after"]["language"]["sha256"] == hash,
        );
        if trace.valid_encoded > 0 {
            a.check("conditioned_feed", trace.language_vector == vector);
            a.compare(
                "actual_graph_language_vector",
                &[1, 32],
                &trace.language_vector,
                "exact",
                false,
                false,
            )?;
        } else {
            a.check("conditioned_no_admission", trace.language_vector.is_empty());
        }
    }
    a.check(
        "geometry",
        packet.samples == num(&row["utterance_samples_after"])?
            && packet.finished == row["final"].as_bool().context("final")?
            && packet.encoded_frames == num(&row["position_after"])?
            && state.acoustic.cache_valid == num(&row["export_cache_valid_after"])?
            && state.acoustic.wave.len() == num(&row["wave_buffer_after_samples"])?
            && state.acoustic.pending.len() == MELS * num(&row["mel_pending_after"])?
            && trace.new_mel.len() == MELS * num(&row["new_mel_frames"])?
            && trace.physical_mel == num(&row["ready_mel_physical"])?
            && trace.valid_mel == num(&row["ready_mel_valid"])?
            && trace.physical_encoded == num(&row["physical_encoded_frames"])?
            && trace.valid_encoded == num(&row["valid_encoded_frames"])?,
    );
    a.check(
        "head_selection",
        packet.raw.is_some() == session.styles.raw()
            && packet.e2e.is_some() == session.styles.e2e(),
    );
    let high = &metadata["ort"]["calls"];
    let keys = if session.engine.head() == PackHead::Ctc {
        [
            "preprocessor",
            "frontend",
            "step",
            "e2e_ctc_head",
            "",
            "raw_ctc_head",
            "",
        ]
    } else {
        [
            "preprocessor",
            "frontend",
            "step",
            "e2e_predict",
            "e2e_joint",
            "raw_predict",
            "raw_joint",
        ]
    };
    let expected = keys.map(|key| {
        if (key.starts_with("raw_") && !session.styles.raw())
            || (key.starts_with("e2e_") && !session.styles.e2e())
        {
            0
        } else {
            high[key].as_u64().unwrap_or(0) as usize
        }
    });
    a.check("physical_call_counts", physical == expected);
    a.compare("packet_waveform", &[pcm.len()], pcm, "exact", false, false)?;
    if !trace.feature_input.is_empty() {
        a.compare(
            "feature_input",
            &[1, trace.feature_input.len()],
            &trace.feature_input,
            "exact",
            false,
            false,
        )?;
    }
    a.compare(
        "new_mel",
        &[1, MELS, trace.new_mel.len() / MELS],
        &trace.new_mel,
        "mel",
        false,
        false,
    )?;
    a.compare(
        "ready_mel",
        &[1, MELS, trace.valid_mel],
        &trace.ready_mel,
        "mel",
        false,
        false,
    )?;
    if trace.valid_encoded > 0 {
        a.compare(
            "front_input",
            &[1, MELS, trace.physical_mel],
            &trace.padded_mel,
            "mel",
            false,
            false,
        )?;
        a.compare(
            "pre_encoded",
            &[1, trace.physical_encoded, channels],
            &trace.pre_encoded,
            "numeric",
            false,
            false,
        )?;
        a.compare(
            "encoded_physical",
            &[1, channels, trace.physical_encoded],
            &trace.encoded_physical,
            "numeric",
            false,
            false,
        )?;
    }
    a.compare(
        "encoded_valid",
        &[1, channels, trace.valid_encoded],
        &trace.encoded_valid,
        "numeric",
        false,
        false,
    )?;
    a.compare(
        "wave_after",
        &[state.acoustic.wave.len()],
        &state.acoustic.wave,
        "exact",
        false,
        false,
    )?;
    a.compare(
        "pending_after",
        &[1, MELS, state.acoustic.pending.len() / MELS],
        &state.acoustic.pending,
        "mel",
        false,
        false,
    )?;
    let cache_after = if let Some(before) = &cache_before {
        // The official archives only retain raw acoustic caches on admitted
        // rows. Check exact no-ready retention from both actual state
        // fingerprints and the official before/after descriptors instead.
        let after = fingerprint_caches(state);
        let reference_retained = ["pt", "ort"].into_iter().all(|lane| {
            ["front", "caches"]
                .into_iter()
                .all(|key| metadata[lane]["before"][key] == metadata[lane]["after"][key])
        });
        a.check(
            "no_ready_cache_unchanged",
            reference_retained && before == &after && trace.valid_encoded == 0,
        );
        Some(after)
    } else {
        for (i, t) in state.acoustic.front.iter().enumerate() {
            a.tensor(&format!("front_state_{i}"), t, false)?;
        }
        for (i, t) in state.acoustic.layers.iter().enumerate() {
            a.tensor(&format!("cache_state_{i}"), t, true)?;
        }
        None
    };
    let raw = packet
        .raw
        .as_ref()
        .zip(state.raw.as_ref())
        .map(|(delta, head)| match &head.decoder {
            StreamDecoder::Rnnt(_) => check_head(
                &mut a,
                "raw",
                delta,
                head,
                metadata,
                profile.blank(TranscriptStyle::Raw),
            ),
            StreamDecoder::Ctc(ctc) => check_ctc_head(&mut a, "raw", delta, head, ctc, metadata),
        })
        .transpose()?;
    let e2e = packet
        .e2e
        .as_ref()
        .zip(state.e2e.as_ref())
        .map(|(delta, head)| match &head.decoder {
            StreamDecoder::Rnnt(_) => check_head(
                &mut a,
                "e2e",
                delta,
                head,
                metadata,
                profile.blank(TranscriptStyle::E2e),
            ),
            StreamDecoder::Ctc(ctc) => check_ctc_head(&mut a, "e2e", delta, head, ctc, metadata),
        })
        .transpose()?;
    a.raw.flush()?;
    counts.record(packet, a.offset);
    counts.bound()?;
    Ok(
        json!({"pass":a.pass,"arrays":a.arrays,"checks":a.checks,"raw":raw,"e2e":e2e,"samples":packet.samples,"encoded_frames":packet.encoded_frames,"cache_valid":state.acoustic.cache_valid,"physical_calls":physical,"cache_before":cache_before,"cache_after":cache_after,"finished":packet.finished,"trace_bytes":a.offset,"row":row}),
    )
}
fn state_zero(session: &V4StreamingSession) -> bool {
    session.state.as_ref().is_some_and(|s| {
        s.samples == 0
            && !s.finished
            && s.acoustic.position == 0
            && s.acoustic.cache_valid == 0
            && s.acoustic.pending.is_empty()
            && s.acoustic.wave.is_empty()
            && s.acoustic.front.iter().chain(&s.acoustic.layers).all(|t| {
                t.view()
                    .data()
                    .as_f32()
                    .is_some_and(|d| d.iter().all(|v| v.to_bits() == 0))
            })
            && [
                (TranscriptStyle::Raw, &s.raw),
                (TranscriptStyle::E2e, &s.e2e),
            ]
            .into_iter()
            .all(|(style, h)| {
                h.as_ref().is_none_or(|h| {
                    h.tokens.is_empty()
                        && h.published.is_empty()
                        && h.published_words == 0
                        && match &h.decoder {
                            StreamDecoder::Rnnt(g) => {
                                g.label == session.engine.profile.blank(style)
                                    && g.frame_offset == 0
                                    && g.h.iter().chain(&g.c).all(|v| v.to_bits() == 0)
                                    && g.prediction.is_none()
                            }
                            StreamDecoder::Ctc(c) => c.previous.is_none() && c.frame_offset == 0,
                        }
                })
            })
    })
}
fn fingerprint_caches(state: &State) -> String {
    let mut hash = Sha256::new();
    for t in state.acoustic.front.iter().chain(&state.acoustic.layers) {
        hash.update(t.shape().dims().len().to_le_bytes());
        for dim in t.shape().dims() {
            hash.update(dim.to_le_bytes());
        }
        hash.update(bytes(t.view().data().as_f32().unwrap_or_default()));
    }
    hex_digest(hash.finalize().as_slice())
}
fn fingerprint_state(state: &State) -> String {
    let mut hash = Sha256::new();
    for n in [
        state.samples,
        state.acoustic.position,
        state.acoustic.cache_valid,
        usize::from(state.finished),
    ] {
        hash.update(n.to_le_bytes());
    }
    hash.update(bytes(&state.acoustic.wave));
    hash.update(bytes(&state.acoustic.pending));
    for t in state.acoustic.front.iter().chain(&state.acoustic.layers) {
        hash.update(bytes(t.view().data().as_f32().unwrap_or_default()));
    }
    for h in state.raw.iter().chain(&state.e2e) {
        match &h.decoder {
            StreamDecoder::Rnnt(g) => {
                hash.update(g.label.to_le_bytes());
                hash.update(g.frame_offset.to_le_bytes());
                hash.update(bytes(&g.h));
                hash.update(bytes(&g.c));
                if let Some(p) = &g.prediction {
                    hash.update(bytes(&p.values));
                    hash.update(bytes(&p.h));
                    hash.update(bytes(&p.c));
                }
            }
            StreamDecoder::Ctc(c) => {
                hash.update(c.previous.unwrap_or(usize::MAX).to_le_bytes());
                hash.update(c.frame_offset.to_le_bytes());
            }
        }
        for t in &h.tokens {
            hash.update(t.id.to_le_bytes());
            hash.update(t.frame.to_le_bytes());
            hash.update(t.confidence.to_le_bytes());
        }
        hash.update(h.published.as_bytes());
        hash.update(h.published_words.to_le_bytes());
    }
    hex_digest(hash.finalize().as_slice())
}
// The independently qualified helper receipts have different explicit schema
// keys. Never accept the other profile's success flag as a fallback.
fn reference_noop_pass(profile: StreamProfile, reference: &Value) -> bool {
    match profile {
        StreamProfile::V4 | StreamProfile::Ctc => reference["pass"] == true,
        StreamProfile::Multilingual => reference["pass_noop"] == true,
    }
}
fn noop_response_valid(packet: &V4StreamingPacket, samples: usize) -> bool {
    packet.finished
        && packet.samples == samples
        && [&packet.raw, &packet.e2e].into_iter().flatten().all(|h| {
            h.text.is_empty()
                && h.words.is_empty()
                && h.tokens.is_empty()
                && h.trace.predictor_inputs.is_empty()
                && h.trace.joint_inputs.is_empty()
                && h.ctc_labels.is_empty()
                && h.ctc_log_probs.is_empty()
        })
        && packet.trace.new_mel.is_empty()
}
#[test]
fn test_streaming_finished_noop_reference_uses_exact_profile_schema() {
    let old = json!({"row":{},"pass":true});
    let conditioned = json!({"row":{},"lanes":{"pt":{},"ort":{}},"pass_noop":true});
    assert!(reference_noop_pass(StreamProfile::V4, &old));
    assert!(reference_noop_pass(StreamProfile::Ctc, &old));
    assert!(!reference_noop_pass(StreamProfile::Ctc, &conditioned));
    assert!(!reference_noop_pass(StreamProfile::Multilingual, &old));
    assert!(!reference_noop_pass(StreamProfile::V4, &conditioned));
    assert!(reference_noop_pass(
        StreamProfile::Multilingual,
        &conditioned
    ));
    assert!(!reference_noop_pass(
        StreamProfile::Multilingual,
        &json!({"pass":true,"pass_noop":false})
    ));
    assert!(!reference_noop_pass(
        StreamProfile::Multilingual,
        &json!({"pass_noop":"true"})
    ));
}

struct CaseRun {
    case: Value,
    pcm: Vec<f32>,
    out: PathBuf,
    session: V4StreamingSession,
    next: usize,
    pass: bool,
    summaries: Vec<Value>,
}
impl CaseRun {
    fn new(
        case: &Value,
        engine: &Arc<V4StreamingEngine>,
        styles: V4StreamingStyles,
        out: &Path,
    ) -> AnyResult<Self> {
        let id = string(&case["id"])?;
        ensure!(
            id.chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'),
            "invalid case id"
        );
        let pcm = case_pcm(case)?;
        let context = case_context(case)?;
        let session = match engine.profile {
            StreamProfile::V4 | StreamProfile::Ctc => engine.start_session(context, styles)?,
            StreamProfile::Multilingual => engine.start_internal(
                context,
                styles,
                // Retain the exact author's acoustic alignment oracle.
                Some((string(&case["language_hint"])?.parse()?, AuthorAlignment)),
            )?,
        };
        Self::with_session(case, pcm, session, out)
    }
    fn with_session(
        case: &Value,
        pcm: Vec<f32>,
        session: V4StreamingSession,
        out: &Path,
    ) -> AnyResult<Self> {
        fs::create_dir(out)?;
        let pass = state_zero(&session);
        write_json(
            &out.join("reset.json"),
            &json!({"pass":pass,"state_sha256":fingerprint_state(session.state.as_ref().context("reset state")?)}),
        )?;
        Ok(Self {
            case: case.clone(),
            pcm,
            out: out.to_owned(),
            session,
            next: 0,
            pass,
            summaries: Vec::new(),
        })
    }
    fn has_packet(&self) -> bool {
        self.case["packets"]
            .as_array()
            .is_some_and(|v| self.next < v.len())
    }
    fn step(&mut self, counts: &mut Counts, physical: &PhysicalCounts) -> AnyResult<()> {
        let p = &self.case["packets"][self.next];
        ensure!(num(&p["row_index"])? == self.next + 1, "packet sequence");
        let metadata = read_json(&p["packet_metadata_path"], &p["packet_metadata_sha256"])?;
        let index = read_json(&p["arrays_index_path"], &p["arrays_index_sha256"])?;
        let row = &metadata["row"];
        let pcm = &self.pcm[num(&row["source_start_sample"])?..num(&row["source_end_sample"])?];
        ensure!(
            digest(&bytes(pcm)) == string(&row["pcm_sha256"])?,
            "packet SHA"
        );
        let key = format!("packet-{:04}", self.next + 1);
        let finished = row["final"].as_bool().context("final flag")?;
        let before = physical.snapshot();
        let cache_before = if num(&row["valid_encoded_frames"])? == 0 {
            Some(fingerprint_caches(
                self.session.state.as_ref().context("cache before packet")?,
            ))
        } else {
            None
        };
        let result = if row["kind"] == "flush" {
            self.session.flush(None)
        } else {
            self.session.push_pcm(pcm, finished, None)
        };
        let actual = physical.delta(before);
        let summary_result = match result {
            Ok(packet) => evaluate_packet(
                &self.session,
                &packet,
                &self.out.join(format!("{key}.f32le")),
                counts,
                PacketEvidence {
                    pcm,
                    metadata: &metadata,
                    index,
                    physical: actual,
                    cache_before,
                },
            ),
            Err(error) => Err(error.into()),
        };
        let summary = match summary_result {
            Ok(s) => s,
            Err(error) => {
                write_json(
                    &self.out.join(format!("{key}-technical-error.json")),
                    &json!({"error":format!("{error:#}"),"row":row,"actual_calls":actual,"terminal_failed":self.session.state.is_none()}),
                )?;
                return Err(error);
            }
        };
        self.pass &= summary["pass"] == true;
        write_json(&self.out.join(format!("{key}.json")), &summary)?;
        self.summaries.push(json!({"pass":summary["pass"],"packet":key,"signature":digest(&serde_json::to_vec(&summary)?)}));
        self.next += 1;
        Ok(())
    }
    fn finish(&mut self, counts: &mut Counts, physical: &PhysicalCounts) -> AnyResult<Value> {
        let before = fingerprint_state(self.session.state.as_ref().context("finished state")?);
        for i in 1..=2 {
            let reference = &self.case["finished_noops"][i - 1];
            let reference = read_json(&reference["path"], &reference["sha256"])?;
            let noopspec = &reference["row"];
            let before_calls = physical.snapshot();
            let packet = if i == 1 {
                self.session.flush(None)?
            } else {
                let pcm = &self.pcm
                    [num(&noopspec["source_start_sample"])?..num(&noopspec["source_end_sample"])?];
                ensure!(
                    digest(&bytes(pcm)) == string(&noopspec["pcm_sha256"])?,
                    "finished noop PCM identity"
                );
                self.session.push_pcm(pcm, false, None)?
            };
            let actual_calls = physical.delta(before_calls);
            let after =
                fingerprint_state(self.session.state.as_ref().context("post-finished state")?);
            let pass = reference_noop_pass(self.session.engine.profile, &reference)
                && actual_calls == [0; 7]
                && before == after
                && noop_response_valid(&packet, self.pcm.len());
            self.pass &= pass;
            counts.api += 1;
            counts.noop += 1;
            counts.bound()?;
            write_json(
                &self.out.join(format!("finished-noop-{i}.json")),
                &json!({"pass":pass,"before":before,"after":after,"actual_calls":actual_calls}),
            )?;
        }
        let state = self.session.state.as_ref().context("final state")?;
        let prev = read_json(&self.case["result"]["path"], &self.case["result"]["sha256"])?;
        for (name, head) in [("raw", &state.raw), ("e2e", &state.e2e)] {
            if let Some(head) = head {
                for lane in ["pt", "ort"] {
                    let accumulated = if self.session.engine.head() == PackHead::Ctc {
                        &prev["results"]
                    } else {
                        &prev["accumulated"]
                    };
                    self.pass &= accumulated[lane][name]["text"] == head.published
                        && close_list(
                            &confidence(&head.tokens),
                            &accumulated[lane][name]["token_confidence"],
                            0.001,
                        );
                }
            }
        }
        let summary = json!({"pass":self.pass,"case":self.case["id"],"packets":self.summaries,"final_fingerprint":before,"final_samples":state.samples,"final_position":state.acoustic.position,"raw_text":state.raw.as_ref().map(|h|h.published.as_str()),"e2e_text":state.e2e.as_ref().map(|h|h.published.as_str())});
        write_json(&self.out.join("result.json"), &summary)?;
        Ok(summary)
    }
}
fn case_context(case: &Value) -> AnyResult<V4StreamContext> {
    V4StreamContext::from_millis(u16::try_from(num(&case["future_context_ms"])?)?)
}
fn case_pcm(case: &Value) -> AnyResult<Vec<f32>> {
    let data = fs::read(string(&case["pcm_path"])?)?;
    ensure!(digest(&data) == string(&case["pcm_sha256"])?, "PCM hash");
    let pcm = float_values(&data)?;
    ensure!(pcm.len() == num(&case["samples"])?, "PCM length");
    Ok(pcm)
}
#[derive(Default)]
struct PhysicalCounts([AtomicUsize; 7]);
impl PhysicalCounts {
    fn snapshot(&self) -> [usize; 7] {
        self.0.each_ref().map(|x| x.load(Ordering::Relaxed))
    }
    fn delta(&self, previous: [usize; 7]) -> [usize; 7] {
        let current = self.snapshot();
        std::array::from_fn(|i| current[i] - previous[i])
    }
}
struct CountedSession {
    session: Box<dyn RuntimeSession>,
    counts: Arc<PhysicalCounts>,
    index: usize,
}
impl RuntimeSession for CountedSession {
    fn run(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>, crate::runtime::RuntimeError> {
        self.counts.0[self.index].fetch_add(1, Ordering::Relaxed);
        self.session.run(inputs)
    }
}
fn instrument(engine: V4StreamingEngine, counts: &Arc<PhysicalCounts>) -> V4StreamingEngine {
    let V4StreamingEngine {
        mel,
        front,
        step,
        raw,
        e2e,
        request,
        active,
        pack_identity,
        profile,
    } = engine;
    let wrap = |session, index| -> Box<dyn RuntimeSession> {
        Box::new(CountedSession {
            session,
            index,
            counts: counts.clone(),
        })
    };
    let acoustic = counts.clone();
    V4StreamingEngine {
        mel: Box::new(move |pcm| {
            acoustic.0[0].fetch_add(1, Ordering::Relaxed);
            mel(pcm)
        }),
        front: wrap(front, 1),
        step: wrap(step, 2),
        e2e: match e2e {
            StreamHead::Rnnt(head) => StreamHead::Rnnt(Box::new(Head {
                tokenizer: head.tokenizer,
                predictor: wrap(head.predictor, 3),
                joiner: wrap(head.joiner, 4),
            })),
            StreamHead::Ctc(head) => StreamHead::Ctc(CtcHead {
                vocabulary: head.vocabulary,
                scorer: wrap(head.scorer, 3),
            }),
        },
        raw: match raw {
            StreamHead::Rnnt(head) => StreamHead::Rnnt(Box::new(Head {
                tokenizer: head.tokenizer,
                predictor: wrap(head.predictor, 5),
                joiner: wrap(head.joiner, 6),
            })),
            StreamHead::Ctc(head) => StreamHead::Ctc(CtcHead {
                vocabulary: head.vocabulary,
                scorer: wrap(head.scorer, 5),
            }),
        },
        request,
        active,
        pack_identity,
        profile,
    }
}
fn exact_counts(
    counts: &Counts,
    expected_api: usize,
    expected_noops: usize,
    expected_front: usize,
    expected_valid: usize,
    expected_heads: usize,
) -> bool {
    (
        counts.api,
        counts.noop,
        counts.front,
        counts.valid,
        counts.heads,
    ) == (
        expected_api,
        expected_noops,
        expected_front,
        expected_valid,
        expected_heads,
    )
}
fn case_output_name(case: &Value) -> AnyResult<&str> {
    let id = string(&case["id"])?;
    ensure!(
        !id.is_empty()
            && id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'),
        "invalid case id"
    );
    Ok(id)
}

#[test]
#[ignore = "requires exact local streaming pack, qualified MKL runtime and frozen private oracle"]
fn test_v4_streaming_native_against_frozen_official_helpers() -> AnyResult<()> {
    let manifest = std::env::var("GIGASTT_V4_STREAM_ORACLE")?;
    let manifest_sha = std::env::var("GIGASTT_V4_STREAM_ORACLE_SHA256")?;
    let manifest = read_json(&json!(manifest), &json!(manifest_sha))?;
    let alternate = read_json(
        &json!(std::env::var("GIGASTT_V4_STREAM_ALTERNATE")?),
        &json!(std::env::var("GIGASTT_V4_STREAM_ALTERNATE_SHA256")?),
    )?;
    let output = PathBuf::from(std::env::var("GIGASTT_V4_STREAM_OUTPUT")?);
    let pack = PathBuf::from(std::env::var("GIGASTT_V4_STREAM_PACK")?);
    let mkl = PathBuf::from(std::env::var("GIGASTT_V4_STREAM_MKL")?);
    let cases = array(&manifest["cases"])?;
    ensure!(cases.len() == 19, "expected exact nineteen standard cases");
    let alt_cases = array(&alternate["cases"])?;
    ensure!(
        alt_cases.len() == 1,
        "expected one alternate partition oracle"
    );
    let alt = &alt_cases[0];
    ensure!(
        alt["source_id"] == "ru_short" && alt["future_context_ms"] == 320,
        "alternate source/profile"
    );
    fs::create_dir(&output)?;
    let counts = Arc::new(PhysicalCounts::default());
    let engine = match V4StreamingEngine::load(&pack, &mkl) {
        Ok(engine) => Arc::new(instrument(engine, &counts)),
        Err(e) => {
            write_json(
                &output.join("load-error.json"),
                &json!({"error":format!("{e:?}"),"actual_calls":counts.snapshot()}),
            )?;
            return Err(e.into());
        }
    };
    let mut actual = Counts::default();
    let mut summaries = BTreeMap::new();
    let mut pass = true;
    let result = (|| -> AnyResult<()> {
        let mut prior = None::<V4StreamingSession>;
        for case in cases {
            let id = case_output_name(case)?;
            let mut run = if let Some(mut session) = prior.take() {
                session.reset(case_context(case)?)?;
                CaseRun::with_session(case, case_pcm(case)?, session, &output.join(id))?
            } else {
                CaseRun::new(case, &engine, V4StreamingStyles::Both, &output.join(id))?
            };
            while run.has_packet() {
                run.step(&mut actual, &counts)?;
            }
            let mut summary = run.finish(&mut actual, &counts)?;
            if let Some(previous) = case["same_context_exact_reset_replay_of"].as_str() {
                let expected: &Value = summaries
                    .get(previous)
                    .context("missing reset replay reference")?;
                let exact = summary["packets"] == expected["packets"]
                    && summary["final_fingerprint"] == expected["final_fingerprint"];
                summary["same_context_reset_bit_exact"] = json!(exact);
                summary["pass"] = json!(summary["pass"] == true && exact);
                write_json(&run.out.join("result.json"), &summary)?;
            }
            pass &= summary["pass"] == true;
            summaries.insert(id.to_owned(), summary);
            prior = Some(run.session);
        }
        pass &= exact_counts(&actual, 1109, 38, 514, 3930, 1028)
            && actual.feature == 1037
            && actual.physical == 4028
            && actual.predict == 1241
            && actual.joint == 2395;
        write_json(
            &output.join("standard-counts.json"),
            &json!({"counts":actual.value(),"physical":counts.snapshot(),"pass":pass}),
        )?;
        drop(prior);
        let id = case_output_name(alt)?;
        let mut run = CaseRun::new(alt, &engine, V4StreamingStyles::Both, &output.join(id))?;
        while run.has_packet() {
            run.step(&mut actual, &counts)?;
        }
        let summary = run.finish(&mut actual, &counts)?;
        pass &= summary["pass"] == true;
        summaries.insert(id.to_owned(), summary);
        drop(run);
        pass &= exact_counts(&actual, 1118, 40, 521, 4044, 1042);
        write_json(
            &output.join("alternate-counts.json"),
            &json!({"counts":actual.value(),"physical":counts.snapshot(),"pass":pass}),
        )?;
        let a = cases
            .iter()
            .find(|c| c["id"] == "ctx160-ru_short")
            .context("missing interleave raw")?;
        let b = cases
            .iter()
            .find(|c| c["id"] == "ctx640-en_short")
            .context("missing interleave e2e")?;
        let mut a = CaseRun::new(
            a,
            &engine,
            V4StreamingStyles::Raw,
            &output.join("interleave-ctx160-ru_short-raw"),
        )?;
        let mut b = CaseRun::new(
            b,
            &engine,
            V4StreamingStyles::E2e,
            &output.join("interleave-ctx640-en_short-e2e"),
        )?;
        let owner_limit = engine
            .start_session(V4StreamContext::Ms320, V4StreamingStyles::Both)
            .is_err();
        pass &= owner_limit;
        while a.has_packet() || b.has_packet() {
            if a.has_packet() {
                a.step(&mut actual, &counts)?;
            }
            if b.has_packet() {
                b.step(&mut actual, &counts)?;
            }
        }
        for (id, run) in [
            ("interleave-ctx160-ru_short-raw", &mut a),
            ("interleave-ctx640-en_short-e2e", &mut b),
        ] {
            let done = run.finish(&mut actual, &counts)?;
            pass &= done["pass"] == true;
            summaries.insert(id.to_owned(), done);
        }
        drop(a);
        drop(b);
        let ownership_released =
            engine.active.load(Ordering::Acquire) == 0 && engine.request.try_lock().is_some();
        pass &= ownership_released;
        write_json(
            &output.join("slot-release.json"),
            &json!({"third_state_rejected":owner_limit,"both_released":ownership_released,"pass":owner_limit&&ownership_released}),
        )?;
        pass &= exact_counts(&actual, 1187, 44, 557, 4266, 1078)
            && actual.feature == 1105
            && actual.physical == 4376
            && counts.snapshot() == [1105, 557, 557, 706, 1302, 614, 1231];
        // Every physical native call is observed by a delegating wrapper; no
        // inferred call count is used as evidence of absent extra execution.
        let physical = counts.snapshot();
        pass &= (
            physical[0],
            physical[1],
            physical[2],
            physical[3] + physical[5],
            physical[4] + physical[6],
        ) == (
            actual.feature,
            actual.front,
            actual.front,
            actual.predict,
            actual.joint,
        );
        Ok(())
    })();
    let failure = result.as_ref().err().map(|e| format!("{e:#}"));
    write_json(
        &output.join("completion.json"),
        &json!({"pass":pass&&result.is_ok(),"failure":failure,"pack_identity":engine.pack_identity(),"counts":actual.value(),"physical_counts":counts.snapshot(),"cases":summaries}),
    )?;
    result?;
    ensure!(
        pass,
        "one or more frozen native streaming parity checks failed"
    );
    Ok(())
}

#[test]
#[ignore = "requires exact local conditioned streaming pack, qualified MKL runtime and frozen private oracle"]
fn test_multilingual_streaming_native_against_frozen_official_helpers() -> AnyResult<()> {
    let manifest = read_json(
        &json!(std::env::var("GIGASTT_MULTILINGUAL_STREAM_ORACLE")?),
        &json!(std::env::var("GIGASTT_MULTILINGUAL_STREAM_ORACLE_SHA256")?),
    )?;
    let output = PathBuf::from(std::env::var("GIGASTT_MULTILINGUAL_STREAM_OUTPUT")?);
    let pack = PathBuf::from(std::env::var("GIGASTT_MULTILINGUAL_STREAM_PACK")?);
    let mkl = PathBuf::from(std::env::var("GIGASTT_V4_STREAM_MKL")?);
    let cases = array(&manifest["cases"])?;
    ensure!(
        cases
            .iter()
            .map(|c| string(&c["id"]))
            .collect::<AnyResult<Vec<_>>>()?
            == [
                "ru_auto_160",
                "en_en_320",
                "kk_kz_640",
                "ky_ky_160",
                "uz_uz_320",
                "mix_ru_en_640",
                "mix_auto_640",
                "en_en_alt_320",
                "en_ru_interleaved_320",
                "en_ru_reset_320"
            ],
        "exact conditioned oracle inventory required"
    );
    fs::create_dir(&output)?;
    let counts = Arc::new(PhysicalCounts::default());
    let loaded = match MultilingualV2StreamingEngine::load(&pack, &mkl) {
        Ok(e) => e,
        Err(e) => {
            write_json(
                &output.join("load-error.json"),
                &json!({"error":format!("{e:?}"),"actual_calls":counts.snapshot()}),
            )?;
            return Err(e.into());
        }
    };
    let shared = Arc::try_unwrap(loaded.shared)
        .map_err(|_| anyhow::anyhow!("native owner not unique before first state"))?;
    let engine = Arc::new(instrument(shared, &counts));
    let mut actual = Counts {
        conditioned: true,
        ..Counts::default()
    };
    let mut summaries = BTreeMap::<String, Value>::new();
    let mut pass = true;
    let result = (|| -> AnyResult<()> {
        // Finished states still own their reservation. Reset the second owner
        // immediately, then release it before the true simultaneous pair.
        // No case or PCM differs from either archived official helper.
        for (index, case) in cases[..7].iter().enumerate() {
            let id = case_output_name(case)?;
            let mut run = CaseRun::new(case, &engine, V4StreamingStyles::Both, &output.join(id))?;
            while run.has_packet() {
                run.step(&mut actual, &counts)?;
            }
            let summary = run.finish(&mut actual, &counts)?;
            pass &= summary["pass"] == true;
            summaries.insert(id.into(), summary);
            if index == 1 {
                let reset = &cases[9];
                let resetid = case_output_name(reset)?;
                let mut session = MultilingualV2StreamingSession {
                    hint: string(&case["language_hint"])?.parse()?,
                    inner: run.session,
                };
                let before = counts.snapshot();
                session.set_language(string(&reset["language_hint"])?.parse()?)?;
                ensure!(
                    counts.delta(before) == [0; 7] && state_zero(&session.inner),
                    "conditioned language reset must clear all state without inference"
                );
                let mut replay = CaseRun::with_session(
                    reset,
                    case_pcm(reset)?,
                    session.inner,
                    &output.join(resetid),
                )?;
                while replay.has_packet() {
                    replay.step(&mut actual, &counts)?;
                }
                let summary = replay.finish(&mut actual, &counts)?;
                pass &= summary["pass"] == true;
                summaries.insert(resetid.into(), summary);
            }
        }
        let mut a = CaseRun::new(
            &cases[7],
            &engine,
            V4StreamingStyles::Both,
            &output.join(case_output_name(&cases[7])?),
        )?;
        let mut b = CaseRun::new(
            &cases[8],
            &engine,
            V4StreamingStyles::Both,
            &output.join(case_output_name(&cases[8])?),
        )?;
        let before = counts.snapshot();
        let limit = engine
            .start_internal(
                V4StreamContext::Ms320,
                V4StreamingStyles::Both,
                Some((LanguageHint::default(), AuthorAlignment)),
            )
            .is_err()
            && counts.delta(before) == [0; 7];
        while a.has_packet() || b.has_packet() {
            if a.has_packet() {
                a.step(&mut actual, &counts)?;
            }
            if b.has_packet() {
                b.step(&mut actual, &counts)?;
            }
        }
        for (index, run) in [(7, &mut a), (8, &mut b)] {
            let summary = run.finish(&mut actual, &counts)?;
            pass &= summary["pass"] == true;
            summaries.insert(case_output_name(&cases[index])?.into(), summary);
        }
        drop(a);
        drop(b);
        let released =
            engine.active.load(Ordering::Acquire) == 0 && engine.request.try_lock().is_some();
        pass &= limit && released;
        write_json(
            &output.join("slot-release.json"),
            &json!({"third_state_rejected":limit,"both_released":released,"pass":limit&&released}),
        )?;
        let interleaved = &summaries["en_ru_interleaved_320"];
        let reset = &summaries["en_ru_reset_320"];
        let identical = interleaved["packets"] == reset["packets"]
            && interleaved["final_fingerprint"] == reset["final_fingerprint"];
        pass &= identical;
        write_json(
            &output.join("conditioned-reset-replay.json"),
            &json!({"pass":identical,"comparison":"fresh simultaneous ru versus completed en reset to ru","actual_schedule":"reset immediately after en before other pair"}),
        )?;
        // All call counts observed from the real six runtime sessions, not inferred from packet geometry.
        let physical = counts.snapshot();
        pass &= exact_counts(&actual, 421, 20, 187, 1518, 374)
            && actual.feature == 388
            && actual.physical == 1552
            && actual.predict == 595
            && actual.joint == 1001;
        pass &= (
            physical[0],
            physical[1],
            physical[2],
            physical[3] + physical[5],
            physical[4] + physical[6],
        ) == (
            actual.feature,
            actual.front,
            actual.front,
            actual.predict,
            actual.joint,
        );
        Ok(())
    })();
    let failure = result.as_ref().err().map(|e| format!("{e:#}"));
    write_json(
        &output.join("completion.json"),
        &json!({"pass":pass&&result.is_ok(),"failure":failure,"pack_identity":engine.pack_identity(),"counts":actual.value(),"physical_counts":counts.snapshot(),"cases":summaries}),
    )?;
    result?;
    ensure!(
        pass,
        "one or more frozen native conditioned streaming parity checks failed"
    );
    Ok(())
}

// Read only an exact archived range. The full reconstructed state's original
// fingerprint proves the tensor order, token bits and stored counters agree.
fn saved_tensor(meta: &Value, path: &Path, key: &str) -> AnyResult<Tensor> {
    let a = &meta["arrays"][key];
    let shape = dims(&a["shape"])?;
    let mut raw = vec![0; num(&a["bytes"])?];
    ensure!(
        raw.len() == shape.iter().product::<usize>() * 4,
        "saved tensor geometry"
    );
    let mut file = File::open(path)?;
    file.seek(SeekFrom::Start(
        a["offset"].as_u64().context("saved offset")?,
    ))?;
    file.read_exact(&mut raw)?;
    ensure!(digest(&raw) == string(&a["sha256"])?, "saved tensor bytes");
    Ok(f32_tensor(&shape, float_values(&raw)?)?)
}
fn saved_values(meta: &Value, path: &Path, key: &str) -> AnyResult<Vec<f32>> {
    let TensorData::F32(data) = saved_tensor(meta, path, key)?.into_data() else {
        anyhow::bail!("saved f32 tensor required")
    };
    Ok(data)
}
fn saved_head(
    meta: &Value,
    path: &Path,
    head: &Value,
    name: &str,
    style: TranscriptStyle,
) -> AnyResult<HeadState> {
    let blank = StreamProfile::Multilingual.blank(style);
    let s = &meta[name]["state"];
    let load = |suffix| saved_values(meta, path, &format!("{name}_state_{suffix}"));
    let prediction = if s["prediction_some"] == true {
        Some(decode::Prediction {
            values: load("prediction")?,
            h: load("next_h")?,
            c: load("next_c")?,
        })
    } else {
        None
    };
    let tokens = array(&head["tokens"])?
        .iter()
        .map(|t| {
            Ok(V4Token {
                id: num(&t["id"])?,
                frame: num(&t["frame"])?,
                confidence: f64::from_bits(
                    t["confidence_bits"]
                        .as_u64()
                        .context("exact selected probability bits")?,
                ),
            })
        })
        .collect::<AnyResult<Vec<_>>>()?;
    ensure!(
        json!(token_ids(&tokens)) == s["tokens"] && json!(frames(&tokens)) == s["frames"],
        "saved token ID/time sequence differs"
    );
    Ok(HeadState {
        decoder: StreamDecoder::Rnnt(GreedyState {
            label: expected_label(&s["previous"], blank)?,
            h: load("hidden_h")?,
            c: load("hidden_c")?,
            prediction,
            frame_offset: num(&s["frame_offset"])?,
        }),
        tokens,
        published: string(&s["published"])?.into(),
        published_words: num(&s["published_words"])?,
        evidence_confidence: None,
    })
}
fn saved_state(case: &Value) -> AnyResult<State> {
    let final_meta = read_json(&case["final_meta"]["path"], &case["final_meta"]["sha256"])?;
    let acoustic = read_json(
        &case["acoustic_meta"]["path"],
        &case["acoustic_meta"]["sha256"],
    )?;
    let path = Path::new(string(&case["final_meta"]["raw_path"])?);
    let cache_path = Path::new(string(&case["acoustic_meta"]["raw_path"])?);
    ensure!(
        final_meta["finished"] == true && final_meta["pass"] == true && acoustic["pass"] == true,
        "saved final/last acoustic packet must be qualified"
    );
    let caches = |prefix: &str, shapes: &[&[usize]]| -> AnyResult<Vec<Tensor>> {
        shapes
            .iter()
            .enumerate()
            .map(|(i, shape)| {
                let value = saved_tensor(&acoustic, cache_path, &format!("{prefix}_{i}"))?;
                ensure!(value.shape().dims() == *shape, "saved physical cache shape");
                Ok(value)
            })
            .collect()
    };
    let head = |name: &str, style| saved_head(&final_meta, path, &case["heads"][name], name, style);
    Ok(State {
        samples: num(&final_meta["samples"])?,
        finished: true,
        acoustic: AcousticCache {
            wave: saved_values(&final_meta, path, "wave_after")?,
            pending: saved_values(&final_meta, path, "pending_after")?,
            position: num(&final_meta["encoded_frames"])?,
            cache_valid: num(&final_meta["cache_valid"])?,
            front: caches("front_state", MULTILINGUAL_STREAMING_FRONT_CACHE_SHAPES)?,
            layers: caches("cache_state", MULTILINGUAL_STREAMING_LAYER_CACHE_SHAPES)?,
        },
        raw: Some(head("raw", TranscriptStyle::Raw)?),
        e2e: Some(head("e2e", TranscriptStyle::E2e)?),
    })
}

#[test]
#[ignore = "model-free replay of exact archived actual finished states; no model or runtime assets"]
fn test_multilingual_finished_noops_from_archived_actual_states() -> AnyResult<()> {
    let manifest = read_json(
        &json!(std::env::var("GIGASTT_MULTILINGUAL_FINISHED_REPLAY")?),
        &json!(std::env::var(
            "GIGASTT_MULTILINGUAL_FINISHED_REPLAY_SHA256"
        )?),
    )?;
    let output = PathBuf::from(std::env::var(
        "GIGASTT_MULTILINGUAL_FINISHED_REPLAY_OUTPUT",
    )?);
    ensure!(
        array(&manifest["cases"])?.len() == 10,
        "fixed exact finished-state inventory"
    );
    fs::create_dir(&output)?;
    let counts = Arc::new(PhysicalCounts::default());
    let engine = Arc::new(instrument(super::tests::finished_replay_engine(), &counts));
    let mut receipts = Vec::new();
    for case in array(&manifest["cases"])? {
        let mut session = engine.start_internal(
            V4StreamContext::from_millis(num(&case["future_context_ms"])?.try_into()?)?,
            V4StreamingStyles::Both,
            Some((string(&case["language_hint"])?.parse()?, AuthorAlignment)),
        )?;
        let state = saved_state(case)?;
        let original = fingerprint_state(&state);
        ensure!(
            original == string(&case["actual_final_fingerprint"])?,
            "exact archived state fingerprint differs"
        );
        session.state = Some(state);
        let pcm = case_pcm(case)?;
        for (i, reference) in array(&case["finished_noops"])?.iter().enumerate() {
            let old = read_json(&reference["actual_path"], &reference["actual_sha256"])?;
            let expected = read_json(&reference["path"], &reference["sha256"])?;
            ensure!(
                old["pass"] == false
                    && old["before"] == original
                    && old["after"] == original
                    && old["actual_calls"] == json!([0, 0, 0, 0, 0, 0, 0]),
                "original actual no-op evidence preserved"
            );
            let row = &expected["row"];
            let before = counts.snapshot();
            let packet = if i == 0 {
                session.flush(None)?
            } else {
                let slice =
                    &pcm[num(&row["source_start_sample"])?..num(&row["source_end_sample"])?];
                ensure!(
                    digest(&bytes(slice)) == string(&row["pcm_sha256"])?,
                    "same archived no-op packet PCM"
                );
                session.push_pcm(slice, false, None)?
            };
            let finished = session.state.as_ref().context("finished no-op state")?;
            let after = fingerprint_state(finished);
            let pass = reference_noop_pass(StreamProfile::Multilingual, &expected)
                && counts.delta(before) == [0; 7]
                && after == original
                && noop_response_valid(&packet, pcm.len());
            let receipt = json!({"case":case["id"],"index":i+1,"pass":pass,"reference_pass_noop":expected["pass_noop"],"original_actual_pass":old["pass"],"reconstructed_before":original,"after":after,"actual_calls":counts.delta(before),"finished":packet.finished,"samples":packet.samples,"encoded_frames":packet.encoded_frames,"raw_present":packet.raw.is_some(),"e2e_present":packet.e2e.is_some(),"raw_empty":packet.raw.as_ref().is_some_and(|d|d.text.is_empty()&&d.words.is_empty()&&d.tokens.is_empty()),"e2e_empty":packet.e2e.as_ref().is_some_and(|d|d.text.is_empty()&&d.words.is_empty()&&d.tokens.is_empty()),"new_mel_empty":packet.trace.new_mel.is_empty()});
            write_json(
                &output.join(format!("{}-noop-{}.json", case_output_name(case)?, i + 1)),
                &receipt,
            )?;
            receipts.push(receipt);
            ensure!(
                pass && packet.encoded_frames == finished.acoustic.position
                    && packet.raw.is_some()
                    && packet.e2e.is_some(),
                "exact reconstructed finished response differs"
            );
        }
    }
    ensure!(
        receipts.len() == 20
            && counts.snapshot() == [0; 7]
            && engine.active.load(Ordering::Acquire) == 0,
        "fixed zero-call replay totals"
    );
    write_json(
        &output.join("completion.json"),
        &json!({"pass":true,"scope":"model-free exact reconstructed state and response only; original frozen neural run remains failed","actual_noop_calls":receipts.len(),"inference_calls":counts.snapshot(),"receipts":receipts}),
    )?;
    Ok(())
}

#[test]
#[ignore = "requires exact local CTC streaming pack, MKL runtime and frozen private oracle"]
fn test_v4_ctc_streaming_native_against_frozen_official_helpers() -> AnyResult<()> {
    let manifest = read_json(
        &json!(std::env::var("GIGASTT_V4_CTC_STREAM_ORACLE")?),
        &json!(std::env::var("GIGASTT_V4_CTC_STREAM_ORACLE_SHA256")?),
    )?;
    let pack = PathBuf::from(std::env::var("GIGASTT_V4_CTC_STREAM_PACK")?);
    let mkl = PathBuf::from(std::env::var("GIGASTT_V4_STREAM_MKL")?);
    let output = PathBuf::from(std::env::var("GIGASTT_V4_CTC_STREAM_OUTPUT")?);
    let cases = array(&manifest["cases"])?;
    ensure!(cases.len() == 16, "expected fixed sixteen CTC cases");
    fs::create_dir(&output)?;
    let counts = Arc::new(PhysicalCounts::default());
    let engine = Arc::new(instrument(
        V4StreamingEngine::load_ctc(&pack, &mkl)?,
        &counts,
    ));
    let mut actual = Counts::default();
    let mut summaries = BTreeMap::<String, Value>::new();
    let mut pass = true;
    let a = cases
        .iter()
        .find(|c| c["id"] == "ctx160-ru_short")
        .context("missing interleave source")?;
    let b = cases
        .iter()
        .find(|c| c["id"] == "ctx640-negation")
        .context("missing interleave source")?;
    let mut a = CaseRun::new(
        a,
        &engine,
        V4StreamingStyles::Both,
        &output.join("ctx160-ru_short"),
    )?;
    let mut b = CaseRun::new(
        b,
        &engine,
        V4StreamingStyles::Both,
        &output.join("ctx640-negation"),
    )?;
    let owner_limit = engine
        .start_session(V4StreamContext::Ms320, V4StreamingStyles::Both)
        .is_err();
    pass &= owner_limit;
    while a.has_packet() || b.has_packet() {
        if a.has_packet() {
            a.step(&mut actual, &counts)?;
        }
        if b.has_packet() {
            b.step(&mut actual, &counts)?;
        }
    }
    for (id, run) in [("ctx160-ru_short", &mut a), ("ctx640-negation", &mut b)] {
        let summary = run.finish(&mut actual, &counts)?;
        pass &= summary["pass"] == true;
        summaries.insert(id.to_owned(), summary);
    }
    drop(a);
    drop(b);
    let released =
        engine.active.load(Ordering::Acquire) == 0 && engine.request.try_lock().is_some();
    pass &= released;
    write_json(
        &output.join("interleave-ownership.json"),
        &json!({"third_state_rejected":owner_limit,"both_released":released}),
    )?;
    let mut prior = None::<V4StreamingSession>;
    for case in cases {
        let id = case_output_name(case)?;
        if summaries.contains_key(id) {
            continue;
        }
        let mut run = if let Some(mut session) = prior.take() {
            session.reset(case_context(case)?)?;
            CaseRun::with_session(case, case_pcm(case)?, session, &output.join(id))?
        } else {
            CaseRun::new(case, &engine, V4StreamingStyles::Both, &output.join(id))?
        };
        while run.has_packet() {
            run.step(&mut actual, &counts)?;
        }
        let mut summary = run.finish(&mut actual, &counts)?;
        if let Some(previous) = case["same_context_exact_reset_replay_of"].as_str() {
            let expected = summaries
                .get(previous)
                .context("missing exact reset reference")?;
            let exact = summary["packets"] == expected["packets"]
                && summary["final_fingerprint"] == expected["final_fingerprint"];
            summary["same_context_reset_bit_exact"] = json!(exact);
            summary["pass"] = json!(summary["pass"] == true && exact);
            write_json(&run.out.join("result.json"), &summary)?;
        }
        pass &= summary["pass"] == true;
        summaries.insert(id.to_owned(), summary);
        prior = Some(run.session);
    }
    drop(prior);
    pass &= exact_counts(&actual, 526, 32, 183, 1743, 366)
        && actual.feature == 463
        && actual.physical == 1840
        && counts.snapshot() == [463, 183, 183, 183, 0, 183, 0]
        && engine.active.load(Ordering::Acquire) == 0
        && engine.request.try_lock().is_some()
        && summaries.len() == 16;
    write_json(
        &output.join("completion.json"),
        &json!({"pass":pass,"counts":actual.value(),"physical":counts.snapshot(),"cases":summaries,"pack_identity":engine.pack_identity()}),
    )?;
    ensure!(pass, "frozen native CTC streaming parity gates failed");
    Ok(())
}
