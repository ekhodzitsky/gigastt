//! Opt-in local comparison to the frozen CPU author and split Multilingual-v2 oracles.

use super::{oracle::*, *};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::PathBuf,
};

fn reference_floats(asset: &Value, shape: &[usize]) -> Result<Vec<f32>> {
    ensure!(
        asset["dtype"] == "f32le" && asset["shape"] == json!(shape),
        "reference dtype/shape"
    );
    let size = number(asset, "bytes")?;
    ensure!(
        size == shape.iter().product::<usize>() * 4,
        "invalid reference byte length"
    );
    let mut archive = File::open(string(asset, "archive")?)?;
    archive.seek(SeekFrom::Start(number(asset, "byte_offset")? as u64))?;
    let mut bytes = vec![0; size];
    archive.read_exact(&mut bytes)?;
    ensure!(
        digest(&bytes) == string(asset, "sha256")?,
        "reference raw range SHA-256"
    );
    let data = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect::<Vec<_>>();
    ensure!(
        data.iter().all(|n| n.is_finite()),
        "nonfinite reference values"
    );
    Ok(data)
}

fn numeric(actual: &[f32], reference: &[f32]) -> Result<Value> {
    ensure!(
        !actual.is_empty() && actual.len() == reference.len(),
        "native/reference shape mismatch"
    );
    let mut sum = 0.0;
    let mut max = 0.0f64;
    let mut bit_changes = 0usize;
    let mut violations = 0usize;
    for (&a, &b) in actual.iter().zip(reference) {
        ensure!(a.is_finite(), "nonfinite actual values");
        let error = (f64::from(a) - f64::from(b)).abs();
        sum += error;
        max = max.max(error);
        bit_changes += usize::from(a.to_bits() != b.to_bits());
        violations += usize::from(error > 0.002 + 0.002 * f64::from(b).abs());
    }
    let mean = sum / actual.len() as f64;
    Ok(
        json!({"pass":violations == 0 && mean <= 0.001,"max_abs":max,"mean_abs":mean,
        "bit_changes":bit_changes,"element_violations":violations,"count":actual.len()}),
    )
}

fn head(
    actual: &V4Transcription,
    case: &Value,
    style: TranscriptStyle,
    out: &Path,
) -> Result<Value> {
    let style_name = style.as_str();
    let refs = &case["result"]["heads"][style_name];
    let trace = &actual.trace;
    let predictors = trace.predictor_inputs.len();
    let joins = trace.joint_inputs.len();
    let rows = trace.joint_inputs.iter().map(|r| r[3]).sum::<usize>();
    let classes = crate::model::multilingual_v2_abi(style).blank_id + 1;
    let ids = actual.tokens.iter().map(|t| t.id).collect::<Vec<_>>();
    let frames = actual.tokens.iter().map(|t| t.frame).collect::<Vec<_>>();
    let probs = actual
        .tokens
        .iter()
        .map(|t| t.confidence)
        .collect::<Vec<_>>();
    let words:Vec<_> = actual.words.iter().zip(&actual.word_spans)
        .map(|(w, s)| json!({"text":w.word,"start":w.start,"end":w.end,
            "confidence":w.confidence,"speaker":w.speaker,"token_indices":s.clone().collect::<Vec<_>>() }))
        .collect();
    let mut arrays = serde_json::Map::new();
    let mut checks = serde_json::Map::new();
    let mut pass = actual.style == style && actual.words.len() == actual.word_spans.len();
    let metadata_valid = actual.duration_s == actual.grid.valid_samples() as f64 / 16_000.0
        && actual.words.iter().all(|w| {
            w.speaker.is_none()
                && w.start >= 0.0
                && w.end >= w.start
                && w.end <= actual.duration_s + 1.0e-9
        });
    pass &= metadata_valid;
    for (lane, reference) in [("author", &refs["author"]), ("split", &refs["split"])] {
        let exact = reference["text"] == actual.text
            && reference["tokens"] == json!(ids)
            && reference["token_frames"] == json!(frames)
            && reference["predictor_inputs"] == json!(trace.predictor_inputs)
            && reference["joint_inputs"] == json!(trace.joint_inputs)
            && reference["predictor_calls"] == predictors
            && reference["joiner_calls"] == joins
            && reference["joint_scored_rows"] == joins * 8
            && reference["valid_joint_rows"] == rows;
        let reference_words = reference["words"]
            .as_array()
            .context("missing reference words")?;
        let words_ok = reference_words.len() == words.len()
            && reference_words.iter().zip(&words).all(|(e, a)| {
                e["text"] == a["text"]
                    && e["token_indices"] == a["token_indices"]
                    && [("start", 1.0e-9), ("end", 1.0e-9), ("confidence", 0.001)]
                        .iter()
                        .all(|&(k, t)| {
                            e[k].as_f64()
                                .zip(a[k].as_f64())
                                .is_some_and(|(e, a)| (e - a).abs() <= t)
                        })
            });
        let confidence = number_array_equal(&probs, &reference["confidence"], 0.001);
        let aggregate = match (
            actual.confidence,
            reference["aggregate_confidence"].as_f64(),
        ) {
            (None, None) => reference["aggregate_confidence"].is_null(),
            (Some(a), Some(b)) => (f64::from(a) - b).abs() <= 0.001,
            _ => false,
        };
        let shift = (actual.grid.frame_shift_seconds()
            - reference["frame_shift_seconds"]
                .as_f64()
                .context("reference frame shift")?)
        .abs()
            <= 1.0e-9;
        pass &= exact && words_ok && confidence && aggregate && shift;
        checks.insert(
            lane.into(),
            json!({"exact":exact,"words":words_ok,
            "confidence":confidence,"aggregate_confidence":aggregate,"shift":shift}),
        );
    }
    for (name, actual, shape) in [
        ("prediction", &trace.prediction, vec![predictors, 320]),
        ("h", &trace.h, vec![predictors, 320]),
        ("c", &trace.c, vec![predictors, 320]),
        ("log_probs", &trace.log_probs, vec![joins, 8, classes]),
    ] {
        arrays.insert(
            name.into(),
            write_floats(&out.join(format!("{name}.f32le")), actual)?,
        );
        for lane in ["author", "split"] {
            let reference = &case["traces"][style_name][lane][name];
            // The archived rows store the same memory order with explicit
            // singleton B/time axes; exact reference shape is checked here.
            let reference_shape = if name == "log_probs" {
                vec![shape[0], 1, 8, 1, classes]
            } else {
                vec![shape[0], 1, 1, 320]
            };
            let values = reference_floats(reference, &reference_shape)?;
            let metrics = numeric(actual, &values)?;
            pass &= metrics["pass"] == true;
            checks.insert(format!("{lane}_{name}"), metrics);
        }
    }
    Ok(
        json!({"pass":pass,"text":actual.text,"tokens":ids,"token_frames":frames,"confidence":probs,
        "words":words,"duration_s":actual.duration_s,"aggregate_confidence":actual.confidence,
        "predictor_inputs":trace.predictor_inputs,"joint_inputs":trace.joint_inputs,
        "predictor_calls":predictors,"joiner_calls":joins,"joint_scored_rows":joins*8,
        "valid_joint_rows":rows,"checks":checks,"arrays":arrays,"metadata_valid":metadata_valid}),
    )
}

fn env(name: &str) -> Result<PathBuf> {
    Ok(std::env::var_os(name)
        .with_context(|| format!("missing {name}"))?
        .into())
}

fn run() -> Result<()> {
    let input = env("GIGASTT_MULTILINGUAL_ORACLE")?;
    let out = env("GIGASTT_MULTILINGUAL_OUTPUT")?;
    let model = env("GIGASTT_MULTILINGUAL_PACK_TEST_DIR")?;
    let mkl = env("GIGASTT_V4_MKL_RUNTIME_DIR")?;
    let source: Value = serde_json::from_slice(&fs::read(input)?)?;
    let cases = source["cases"].as_array().context("missing cases")?;
    let ids = [
        "ru_short_auto",
        "ru_short_ru",
        "ru_short_ru_en",
        "en_short_en",
        "kk_auto",
        "kk_kk",
        "ky_ky",
        "uz_uz",
        "ru_long_auto",
        "padded_auto",
    ];
    ensure!(
        cases.len() == ids.len()
            && cases
                .iter()
                .zip(ids)
                .all(|(c, id)| c["fixture"]["id"] == id),
        "unexpected case count/order"
    );
    fs::create_dir(&out)?;
    let begin = std::time::Instant::now();
    let engine = MultilingualV2Engine::load(&model, &mkl)?;
    let startup_seconds = begin.elapsed().as_secs_f64();
    let mut results = Vec::new();
    let mut counts = [0usize; 5];
    let mut encoded_hashes = Vec::new();
    for (case, id) in cases.iter().zip(ids) {
        let started = std::time::Instant::now();
        let f = &case["fixture"];
        let dir = out.join(id);
        fs::create_dir(&dir)?;
        let pcm = read_floats(Path::new(string(f, "pcm_path")?), string(f, "pcm_sha256")?)?;
        let hint = string(f, "hint")?.parse::<LanguageHint>()?;
        let language = reference_floats(&case["acoustic"]["author"]["language_vector"], &[1, 32])?;
        ensure!(
            hint.as_vector()
                .iter()
                .map(|f| f.to_bits())
                .eq(language.iter().map(|f| f.to_bits())),
            "language vector does not match frozen author bits"
        );
        ensure!(pcm.len() == number(f, "samples")?, "PCM shape mismatch");
        let logical = number(f, "logical_samples")?;
        let actual = engine.transcribe_both(V4Pcm::padded(&pcm, logical), hint, None)?;
        let grid = actual.raw.grid;
        let geometry = grid == actual.e2e.grid
            && grid.physical_samples() == pcm.len()
            && grid.valid_samples() == logical
            && grid.mel_frames() == number(f, "mel_frames")?
            && grid.valid_mel_frames() == number(f, "valid_mel_frames")?
            && grid.valid_encoder_frames() == number(f, "valid_encoder_frames")?
            && grid.encoder_frames() == number(f, "physical_encoder_frames")?;
        let m = grid.mel_frames();
        let t = grid.encoder_frames();
        let features = feature_numeric(
            &actual.features,
            &reference_floats(&case["acoustic"]["author"]["features"], &[1, 64, m])?,
        )?;
        let encoded_author = numeric(
            &actual.encoded,
            &reference_floats(&case["acoustic"]["author"]["encoded"], &[1, 1024, t])?,
        )?;
        let encoded_split = numeric(
            &actual.encoded,
            &reference_floats(&case["acoustic"]["split"]["encoded"], &[1, 1024, t])?,
        )?;
        let encoded = write_floats(&dir.join("encoded.f32le"), &actual.encoded)?;
        encoded_hashes.push(string(&encoded, "sha256")?.to_owned());
        let arrays = json!({"features":write_floats(&dir.join("features.f32le"), &actual.features)?,
            "language":write_floats(&dir.join("language_vector.f32le"), &language)?,"encoded":encoded});
        let mut heads = serde_json::Map::new();
        let mut pass = geometry
            && features["pass"] == true
            && encoded_author["pass"] == true
            && encoded_split["pass"] == true;
        for (style, value) in [
            (TranscriptStyle::Raw, &actual.raw),
            (TranscriptStyle::E2e, &actual.e2e),
        ] {
            let head_dir = dir.join(style.as_str());
            fs::create_dir(&head_dir)?;
            let head = head(value, case, style, &head_dir)?;
            pass &= head["pass"] == true;
            counts[1] += 1;
            counts[2] += number(&head, "predictor_calls")?;
            counts[3] += number(&head, "joiner_calls")?;
            counts[4] += number(&head, "joint_scored_rows")?;
            heads.insert(style.as_str().into(), head);
        }
        counts[0] += 1;
        let result = json!({"id":id,"pass":pass,"hint":f["hint"],"geometry":geometry,
            "planned_geometry":case["result"]["geometry"],"features":features,"encoded_author":encoded_author,
            "encoded_split":encoded_split,"heads":heads,"arrays":arrays,"elapsed_seconds":started.elapsed().as_secs_f64()});
        fs::write(dir.join("result.json"), serde_json::to_vec_pretty(&result)?)?;
        results.push(result);
    }
    let distinct_hints = encoded_hashes[0] != encoded_hashes[1]
        && encoded_hashes[0] != encoded_hashes[2]
        && encoded_hashes[4] != encoded_hashes[5];
    let pass = results.iter().all(|r| r["pass"] == true)
        && distinct_hints
        && counts == [10, 20, 879, 989, 7912];
    fs::write(
        out.join("results.json"),
        serde_json::to_vec_pretty(&json!({
            "pass":pass,"pack_identity":engine.pack_identity(),"startup_seconds":startup_seconds,
            "elapsed_seconds":begin.elapsed().as_secs_f64(),"hint_contrast_nonvacuous":distinct_hints,
            "counts":{"encode_schedule":counts[0],"greedy_schedule":counts[1],"predictor_trace":counts[2],
                "joiner_trace":counts[3],"joint_rows_trace":counts[4]},"cases":results,
        }))?,
    )?;
    ensure!(
        pass,
        "Multilingual-v2 native oracle failed; all completed results retained"
    );
    Ok(())
}

#[test]
#[ignore = "local exact Multilingual-v2 model-backed differential, frozen CPU-only pack"]
fn test_multilingual_native_exact_author_and_split_oracles() -> Result<()> {
    run()
}
