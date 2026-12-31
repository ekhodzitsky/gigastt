//! Opt-in local model-backed differential test with externally frozen author data.
//! Inputs and outputs are private operator-supplied files, not test fixtures in git.
pub(super) use super::tests::fixtures::{asset, digest, number, read_floats, string, write_floats};
use super::{
    tests::{reference_weighted_confidence, word_timing::exact_full_context_archive},
    *,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{env::var, fs, path::PathBuf};

pub(super) fn numeric(data: &[f32], reference: &Value) -> Result<Value> {
    let expected = asset(reference)?;
    if data.len() != expected.len() || data.is_empty() {
        return Ok(
            json!({"pass":false,"actual_elements":data.len(),"expected_elements":expected.len()}),
        );
    }
    Ok(differences(data, &expected, false))
}

pub(super) fn differences(actual: &[f32], expected: &[f32], details: bool) -> Value {
    let mut sum = 0.0;
    let mut max = 0.0f64;
    let mut bit_changes = 0usize;
    let mut violations = 0usize;
    for (&a, &b) in actual.iter().zip(expected) {
        let error = (f64::from(a) - f64::from(b)).abs();
        sum += error;
        max = max.max(error);
        bit_changes += usize::from(a.to_bits() != b.to_bits());
        violations += usize::from(error > 0.002 + 0.002 * f64::from(b).abs());
    }
    let mean = sum / actual.len() as f64;
    let mut report = json!({"pass":violations==0&&mean<=0.001,"max_abs":max,"mean_abs":mean});
    if details {
        report["bit_changes"] = json!(bit_changes);
        report["element_violations"] = json!(violations);
        report["count"] = json!(actual.len());
    }
    report
}
pub(super) fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.iter()
        .map(|x| x.to_bits())
        .eq(b.iter().map(|x| x.to_bits()))
}

pub(super) fn feature_numeric(data: &[f32], reference: &[f32]) -> Result<Value> {
    ensure!(
        data.len() == reference.len() && !data.is_empty(),
        "feature shape mismatch"
    );
    let floor = f64::from(1.0e-9_f32.ln());
    let mut max = 0.0_f64;
    let mut active_max = 0.0_f64;
    let mut active_sum = 0.0_f64;
    let mut active = 0;
    for (&a, &b) in data.iter().zip(reference) {
        let error = (f64::from(a) - f64::from(b)).abs();
        max = max.max(error);
        if (f64::from(b) - floor).abs() > 0.05 {
            active += 1;
            active_max = active_max.max(error);
            active_sum += error;
        }
    }
    let mean = active_sum / f64::from(active.max(1));
    Ok(
        json!({"max_abs":max,"active_max_abs":active_max,"active_mean_abs":mean,"active_count":active,"pass":max<0.001&&active_max<0.001&&mean<0.00001}),
    )
}
pub(super) fn number_array_equal(actual: &[f64], expected: &Value, tolerance: f64) -> bool {
    expected.as_array().is_some_and(|arr| {
        arr.len() == actual.len()
            && actual
                .iter()
                .zip(arr)
                .all(|(a, b)| b.as_f64().is_some_and(|b| (a - b).abs() <= tolerance))
    })
}

#[path = "head_report.rs"]
mod head_report;
pub(super) use head_report::HeadReport;

fn check_trajectories(report: &mut HeadReport<'_>, reference: &Value) -> Result<()> {
    for (backend, trajectory) in [
        ("author", &reference["author_instrumented"]),
        ("split", &reference["split_ort"]),
    ] {
        let exact = report.exact_trace(trajectory);
        let confidence = number_array_equal(&report.probs, &trajectory["confidence"], 0.001);
        let expected = reference[format!("{backend}_word_confidence_groups")]
            .as_array()
            .context("missing word groups")?;
        let groups = report.words_match(expected, true);
        report.pass &= exact && confidence && groups;
        report.checks.insert(
            format!("{backend}_trajectory"),
            json!({"exact":exact,"confidence":confidence,"groups":groups}),
        );
    }
    Ok(())
}

fn head_output(result: &V4Transcription, reference: &Value, dir: &Path) -> Result<Value> {
    let mut report = HeadReport::new(result);
    report.traces(dir, |backend, name, data| {
        numeric(data, &reference[format!("{backend}_trace")][name])
    })?;
    let metadata_ok = result.duration_s.to_bits()
        == (result.grid.valid_samples() as f64 / 16_000.0).to_bits()
        && report.valid_intervals();
    let confidence_ok = match (report.aggregate, reference_weighted_confidence(reference)?) {
        (None, None) => true,
        (Some(a), Some(b)) => (f64::from(a) - b).abs() <= 0.001,
        _ => false,
    };
    let official = &reference["official"];
    let exact = report.exact_tokens(official);
    let words = official["words"]
        .as_array()
        .context("missing official words")?;
    let official_words = report.words_match(words, false);
    let counts = report.exact_counts(&official["counts"]);
    report.pass &= exact && official_words && counts && metadata_ok && confidence_ok;
    check_trajectories(&mut report, reference)?;
    Ok(report.summary(json!({
        "exact_official":exact,"metadata_ok":metadata_ok,"aggregate_confidence_ok":confidence_ok,
        "style":result.style.as_str(),"official_words":official_words,"official_counts":counts
    })))
}

fn geometry(result: &V4DualTranscription, case: &Value) -> Result<bool> {
    let grid = result.raw.grid;
    ensure!(grid == result.e2e.grid, "different head geometry");
    Ok(grid.physical_samples() == number(case, "samples")?
        && grid.valid_samples() == number(case, "logical_samples")?
        && grid.mel_frames() == number(case, "mel_frames")?
        && grid.valid_mel_frames() == number(case, "valid_mel_frames")?
        && grid.encoder_frames() == number(case, "encoded_physical_frames")?
        && grid.valid_encoder_frames() == number(case, "encoded_frames")?
        && (grid.frame_shift_seconds()
            - case["frame_shift_seconds"]
                .as_f64()
                .context("frame shift")?)
        .abs()
            <= 1e-9)
}

fn evaluate(
    result: &V4DualTranscription,
    (case, reference): (&Value, &[f32]),
    lane: &str,
    dir: &Path,
) -> Result<Value> {
    let grid = result.raw.grid;
    let geometry_ok = geometry(result, case)?;
    let features = feature_numeric(&result.features, reference)?;
    let feature_exact = same_bits(&result.features, reference);
    let encoder_author = numeric(&result.encoded, &case["acoustic"]["author_encoded"])?;
    let encoder_split = numeric(&result.encoded, &case["acoustic"]["split_encoded"])?;
    let raw_dir = dir.join("raw");
    let e2e_dir = dir.join("e2e");
    fs::create_dir(&raw_dir)?;
    fs::create_dir(&e2e_dir)?;
    let raw = head_output(&result.raw, &case["heads"]["raw"], &raw_dir)?;
    let e2e = head_output(&result.e2e, &case["heads"]["e2e"], &e2e_dir)?;
    let style_ok =
        result.raw.style == TranscriptStyle::Raw && result.e2e.style == TranscriptStyle::E2e;
    let pass = style_ok
        && geometry_ok
        && features["pass"] == true
        && (lane != "author_features" || feature_exact)
        && encoder_author["pass"] == true
        && encoder_split["pass"] == true
        && raw["pass"] == true
        && e2e["pass"] == true;
    Ok(
        json!({"pass":pass,"case":case["id"],"lane":lane,"geometry_ok":geometry_ok,"style_ok":style_ok,"geometry":{"physical_samples":grid.physical_samples(),"valid_samples":grid.valid_samples(),"physical_mel":grid.mel_frames(),"valid_mel":grid.valid_mel_frames(),"physical_encoder":grid.encoder_frames(),"valid_encoder":grid.valid_encoder_frames(),"frame_shift":grid.frame_shift_seconds()},"features":write_floats(&dir.join("features.f32le"),&result.features)?,"encoded":write_floats(&dir.join("encoded.f32le"),&result.encoded)?,"feature_metrics":features,"feature_exact":feature_exact,"encoder_author":encoder_author,"encoder_split":encoder_split,"raw":raw,"e2e":e2e}),
    )
}

fn check_public_api(engine: &V4Engine) -> Result<()> {
    // Model-free validation of the actual public API; neither request may
    // reach a native stage. No partial dual transcript is returned.
    let cancelled = AtomicBool::new(true);
    let result = engine.transcribe_both(V4Pcm::full(&[0.; 320]), Some(&cancelled));
    ensure!(
        matches!(result, Err(GigasttError::Cancelled)),
        "pre-cancelled dual request"
    );
    let short = engine.transcribe(V4Pcm::full(&[0.; 319]), TranscriptStyle::Raw, None);
    ensure!(
        matches!(short, Err(GigasttError::InvalidAudio { .. })),
        "invalid audio request"
    );
    Ok(())
}
pub(super) fn case_audio(case: &Value) -> Result<Vec<f32>> {
    read_floats(
        Path::new(string(case, "pcm_path")?),
        string(case, "pcm_sha256")?,
    )
}

fn run_case(engine: &V4Engine, case: &Value, lane: &str, output: &Path) -> Result<Value> {
    let key = string(case, "id")?;
    ensure!(
        key.chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'),
        "invalid case ID"
    );
    let dir = output.join(format!("{lane}-{key}"));
    fs::create_dir(&dir)?;
    let samples = number(case, "samples")?;
    let logical = number(case, "logical_samples")?;
    let grid = V4FrameGrid::new(samples, logical)?;
    let reference_features = asset(&case["features"])?;
    let result = if lane == "author_features" {
        let _slot = engine.acquire(None)?;
        engine.decode_both(reference_features.clone(), grid, None)?
    } else {
        let pcm = case_audio(case)?;
        ensure!(pcm.len() == samples, "PCM sample count mismatch");
        engine.transcribe_both(V4Pcm::padded(&pcm, logical), None)?
    };
    let summary = evaluate(&result, (case, &reference_features), lane, &dir)?;
    fs::write(
        dir.join("result.json"),
        serde_json::to_vec_pretty(&summary)?,
    )?;
    Ok(summary)
}

#[test]
#[ignore = "requires exact qualified local v4 artifacts and frozen author oracle"]
fn test_v4_native_engine_against_frozen_author_oracle() -> Result<()> {
    let manifest = PathBuf::from(var("GIGASTT_V4_ENGINE_ORACLE")?);
    let output = PathBuf::from(var("GIGASTT_V4_ENGINE_ORACLE_OUTPUT")?);
    let pack = PathBuf::from(var("GIGASTT_V4_ENGINE_ORACLE_PACK")?);
    let mkl = PathBuf::from(var("GIGASTT_V4_ENGINE_ORACLE_MKL")?);
    let data = read_manifest(&manifest)?;
    let cases = data["cases"].as_array().context("missing cases")?;
    ensure!(cases.len() == 11, "expected fixed eleven-case suite");
    fs::create_dir(&output)?;
    let engine = V4Engine::load(&pack, &mkl)?;
    check_public_api(&engine)?;
    let mut summaries = Vec::new();
    for lane in ["author_features", "native_pcm"] {
        for case in cases {
            summaries.push(run_case(&engine, case, lane, &output)?);
        }
    }
    let pass = summaries.iter().all(|s| s["pass"] == true);
    let calls = |key: &str| {
        summaries
            .iter()
            .flat_map(|s| [&s["raw"], &s["e2e"]])
            .map(|h| h[key].as_u64().unwrap_or_default())
            .sum::<u64>()
    };
    fs::write(
        output.join("completion.json"),
        serde_json::to_vec_pretty(
            &json!({"pass":pass,"pack_identity":engine.pack_identity(),"public_api_pre_cancelled":true,"public_api_invalid_pcm":true,"case_count":cases.len(),"encoder_calls":summaries.len(),"head_trajectories":summaries.len()*2,"predictor_calls":calls("predictor_calls"),"joiner_calls":calls("joiner_calls"),"cases":summaries}),
        )?,
    )?;
    ensure!(pass, "one or more frozen v4 parity gates failed");
    Ok(())
}

#[test]
fn test_v4_saved_regression_roundtrips_archive_and_rejects_one_ulp() -> Result<()> {
    let make_summary = |end: f64, path: &str, metric: f64| {
        let asset = json!({"sha256":"same-contents", "path":path});
        let head = json!({"text":"known word", "words":[{"end":end}], "checks":{"diagnostic":metric},
            "arrays":{"prediction":asset,"h":asset,"c":asset,"log_probs":asset}});
        json!({"features":asset, "encoded":asset, "raw":head, "e2e":head})
    };
    let expected = 2.8799999999999994_f64;
    let current = make_summary(expected, "actual-output.f32le", 1e-7);
    let stored = serde_json::to_string(&make_summary(expected, "archived-output.f32le", 1e-5))?;
    let archived: Value = serde_json::from_str(&stored)?;
    // The test-only float_roundtrip feature preserves the exact stored f64.
    // Artifact paths and descriptive numeric metrics are not in the gate.
    assert_eq!(
        archived["raw"]["words"][0]["end"]
            .as_f64()
            .map(f64::to_bits),
        Some(expected.to_bits())
    );
    assert!(exact_full_context_archive(&current, &archived));
    let changed = make_summary(expected.next_down(), "actual-output.f32le", 1e-7);
    assert!(!exact_full_context_archive(&changed, &archived));
    Ok(())
}

fn read_manifest(path: &Path) -> Result<Value> {
    let bytes = fs::read(path)?;
    let hash = var("GIGASTT_V4_ENGINE_ORACLE_SHA256")?;
    ensure!(digest(&bytes) == hash, "oracle manifest SHA mismatch");
    Ok(serde_json::from_slice(&bytes)?)
}
fn regression_input() -> Result<(Value, Value)> {
    let oracle = read_manifest(Path::new(&var("GIGASTT_V4_ENGINE_ORACLE")?))?;
    let case = oracle["cases"]
        .as_array()
        .context("missing cases")?
        .iter()
        .find(|c| c["id"] == "ru_short")
        .context("missing ru_short")?;

    let bytes = fs::read(var("GIGASTT_V4_ENGINE_ARCHIVE")?)?;
    let hash = var("GIGASTT_V4_ENGINE_ARCHIVE_SHA256")?;
    ensure!(
        digest(&bytes) == hash,
        "archived native result SHA mismatch"
    );
    let archived: Value = serde_json::from_slice(&bytes)?;
    ensure!(
        archived["case"] == "ru_short"
            && archived["lane"] == "native_pcm"
            && archived["pass"] == true,
        "archived native lane mismatch"
    );
    Ok((case.clone(), archived))
}

#[test]
#[ignore = "one exact local full-context regression after native streaming decoder refactor"]
fn test_v4_full_context_ru_short_streaming_refactor_regression() -> Result<()> {
    let (case, archived) = regression_input()?;
    let case = &case;
    let output = PathBuf::from(var("GIGASTT_V4_ENGINE_ORACLE_OUTPUT")?);
    fs::create_dir(&output)?;
    let pcm = case_audio(case)?;
    ensure!(
        pcm.len() == number(case, "samples")? && pcm.len() == number(case, "logical_samples")?,
        "unexpected ru_short geometry"
    );
    let native = V4Engine::load(
        Path::new(&var("GIGASTT_V4_ENGINE_ORACLE_PACK")?),
        Path::new(&var("GIGASTT_V4_ENGINE_ORACLE_MKL")?),
    )?;
    let result = native.transcribe_both(V4Pcm::full(&pcm), None)?;
    let features = asset(&case["features"])?;
    let summary = evaluate(&result, (case, &features), "native_pcm", &output)?;
    let exact = exact_full_context_archive(&summary, &archived);
    let pass = exact && summary["pass"] == true;
    fs::write(
        output.join("completion.json"),
        serde_json::to_vec_pretty(
            &json!({"pass":pass,"archived_bits_metadata_exact":exact,"encoder_calls":1,"head_trajectories":2,"summary":summary}),
        )?,
    )?;
    ensure!(
        pass,
        "full-context regression was not exactly equal to archived native output"
    );
    Ok(())
}
