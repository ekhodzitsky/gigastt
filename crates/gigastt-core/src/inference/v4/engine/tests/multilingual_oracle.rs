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
    let (chunks, _) = bytes.as_chunks::<4>();
    let data: Vec<_> = chunks.iter().map(|b| f32::from_le_bytes(*b)).collect();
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
    ensure!(
        actual.iter().all(|a| a.is_finite()),
        "nonfinite actual values"
    );
    Ok(differences(actual, reference, true))
}

fn check_lane(report: &mut HeadReport<'_>, lane: &str, reference: &Value) -> Result<()> {
    let exact = report.exact_trace(reference);
    let words = reference["words"]
        .as_array()
        .context("missing reference words")?;
    let words_ok = report.words_match(words, true);
    let confidence = number_array_equal(&report.probs, &reference["confidence"], 0.001);
    let aggregate = match (report.aggregate, reference["aggregate_confidence"].as_f64()) {
        (None, None) => reference["aggregate_confidence"].is_null(),
        (Some(a), Some(b)) => (f64::from(a) - b).abs() <= 0.001,
        _ => false,
    };
    let expected_shift = reference["frame_shift_seconds"]
        .as_f64()
        .context("reference frame shift")?;
    let shift = (report.actual.grid.frame_shift_seconds() - expected_shift).abs() <= 1e-9;
    report.pass &= exact && words_ok && confidence && aggregate && shift;
    report.checks.insert(
        lane.into(),
        json!({"exact":exact,"words":words_ok,
        "confidence":confidence,"aggregate_confidence":aggregate,"shift":shift}),
    );
    Ok(())
}

fn head(
    actual: &V4Transcription,
    case: &Value,
    style: TranscriptStyle,
    out: &Path,
) -> Result<Value> {
    let style_name = style.as_str();
    let refs = &case["result"]["heads"][style_name];

    let mut report = HeadReport::new(actual);
    let metadata_valid = actual.duration_s == actual.grid.valid_samples() as f64 / 16_000.0
        && report.valid_intervals();
    report.pass = actual.style == style && metadata_valid;
    for lane in ["author", "split"] {
        check_lane(&mut report, lane, &refs[lane])?;
    }
    report.traces(out, |lane, name, data| {
        let reference = &case["traces"][style_name][lane][name];
        let trace = &actual.trace;
        // Archived rows have explicit singleton batch and time axes.
        let values = if name == "log_probs" {
            let classes = crate::model::multilingual_v2_abi(style).blank_id + 1;
            reference_floats(reference, &[trace.joint_inputs.len(), 1, 8, 1, classes])?
        } else {
            reference_floats(reference, &[trace.predictor_inputs.len(), 1, 1, 320])?
        };
        numeric(data, &values)
    })?;
    Ok(report.summary(json!({"metadata_valid":metadata_valid})))
}

fn env(name: &str) -> Result<PathBuf> {
    Ok(std::env::var_os(name)
        .with_context(|| format!("missing {name}"))?
        .into())
}

fn recognize(
    engine: &MultilingualV2Engine,
    case: &Value,
) -> Result<(V4DualTranscription, Vec<f32>, bool)> {
    let f = &case["fixture"];
    let pcm = case_audio(f)?;
    let hint = string(f, "hint")?.parse::<LanguageHint>()?;
    let language = reference_floats(&case["acoustic"]["author"]["language_vector"], &[1, 32])?;
    ensure!(
        same_bits(&hint.as_vector(), &language),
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
    Ok((actual, language, geometry))
}

fn acoustic(actual: &V4DualTranscription, case: &Value) -> Result<[Value; 3]> {
    let grid = actual.raw.grid;
    let source = &case["acoustic"];
    let features = reference_floats(&source["author"]["features"], &[1, 64, grid.mel_frames()])?;
    let features = feature_numeric(&actual.features, &features)?;
    let encoded = |lane: &str| {
        let expected =
            reference_floats(&source[lane]["encoded"], &[1, 1024, grid.encoder_frames()])?;
        numeric(&actual.encoded, &expected)
    };
    Ok([features, encoded("author")?, encoded("split")?])
}

#[derive(Default)]
struct Suite {
    results: Vec<Value>,
    counts: [usize; 5],
    encoded_hashes: Vec<String>,
}
impl Suite {
    fn heads(
        &mut self,
        actual: &V4DualTranscription,
        case: &Value,
        dir: &Path,
    ) -> Result<serde_json::Map<String, Value>> {
        let mut heads = serde_json::Map::new();
        for (style, value) in [
            (TranscriptStyle::Raw, &actual.raw),
            (TranscriptStyle::E2e, &actual.e2e),
        ] {
            let head_dir = dir.join(style.as_str());
            fs::create_dir(&head_dir)?;
            let head = head(value, case, style, &head_dir)?;
            self.counts[1] += 1;
            self.counts[2] += number(&head, "predictor_calls")?;
            self.counts[3] += number(&head, "joiner_calls")?;
            self.counts[4] += number(&head, "joint_scored_rows")?;
            heads.insert(style.as_str().into(), head);
        }
        self.counts[0] += 1;
        Ok(heads)
    }
    fn run_case(&mut self, engine: &MultilingualV2Engine, case: &Value, out: &Path) -> Result<()> {
        let started = std::time::Instant::now();
        let f = &case["fixture"];
        let id = string(f, "id")?;
        let dir = out.join(id);
        fs::create_dir(&dir)?;
        let (actual, language, geometry) = recognize(engine, case)?;
        let metrics = acoustic(&actual, case)?;
        let encoded = write_floats(&dir.join("encoded.f32le"), &actual.encoded)?;
        self.encoded_hashes
            .push(string(&encoded, "sha256")?.to_owned());
        let arrays = json!({"features":write_floats(&dir.join("features.f32le"), &actual.features)?,
            "language":write_floats(&dir.join("language_vector.f32le"), &language)?,"encoded":encoded});
        let heads = self.heads(&actual, case, &dir)?;
        let pass = geometry
            && metrics.iter().all(|m| m["pass"] == true)
            && heads.values().all(|h| h["pass"] == true);
        let [features, encoded_author, encoded_split] = metrics;
        let result = json!({"id":id,"pass":pass,"hint":f["hint"],"geometry":geometry,
            "planned_geometry":case["result"]["geometry"],"features":features,"encoded_author":encoded_author,
            "encoded_split":encoded_split,"heads":heads,"arrays":arrays,"elapsed_seconds":started.elapsed().as_secs_f64()});
        fs::write(dir.join("result.json"), serde_json::to_vec_pretty(&result)?)?;
        self.results.push(result);
        Ok(())
    }
    fn finish(
        self,
        out: &Path,
        engine: &MultilingualV2Engine,
        timing: (std::time::Instant, f64),
    ) -> Result<()> {
        let Self {
            encoded_hashes,
            counts,
            results,
        } = self;
        let (begin, startup_seconds) = timing;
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
}

#[test]
#[ignore = "local exact Multilingual-v2 model-backed differential, frozen CPU-only pack"]
fn test_multilingual_native_exact_author_and_split_oracles() -> Result<()> {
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
        cases.iter().map(|c| &c["fixture"]["id"]).eq(ids),
        "unexpected case count/order"
    );
    fs::create_dir(&out)?;
    let begin = std::time::Instant::now();
    let engine = MultilingualV2Engine::load(&model, &mkl)?;
    let startup_seconds = begin.elapsed().as_secs_f64();
    let mut suite = Suite::default();
    for case in cases {
        suite.run_case(&engine, case, &out)?;
    }
    suite.finish(&out, &engine, (begin, startup_seconds))
}
