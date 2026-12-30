//! Private exact source oracle loaded only by explicitly selected ignored tests.

use std::{
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

use super::*;

pub(in crate::inference::v4) fn local_env(name: &str) -> Result<PathBuf> {
    std::env::var_os(name)
        .context(format!("missing {name}"))
        .map(PathBuf::from)
}

pub(in crate::inference::v4) fn local_json(name: &str) -> Result<Value> {
    serde_json::from_slice(&fs::read(local_env(name)?)?).context("parse local oracle")
}

pub(in crate::inference::v4) fn write_json(path: PathBuf, data: &Value) -> Result<()> {
    fs::write(path, serde_json::to_vec_pretty(data)?)?;
    Ok(())
}

fn digest(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    crate::sha256::hex_lower(&Sha256::digest(bytes))
}

pub(in crate::inference::v4) fn local_pcm(asset: &Value) -> Result<Vec<f32>> {
    let path = asset["path"]
        .as_str()
        .context("missing float32 asset path")?;
    let bytes = fs::read(path)?;
    ensure!(
        asset["bytes"].as_u64() == Some(bytes.len() as u64),
        "float32 asset size"
    );
    ensure!(
        asset["sha256"].as_str() == Some(digest(&bytes).as_str()),
        "float32 asset SHA-256"
    );
    let (raw, rem) = bytes.as_chunks::<4>();
    ensure!(rem.is_empty(), "partial float32 value");
    let x: Vec<_> = raw.iter().map(|n| f32::from_le_bytes(*n)).collect();
    ensure!(
        x.iter().all(|v| v.is_finite()),
        "non-finite float32 reference"
    );
    Ok(x)
}

fn equal_bins(actual: &[f32], expected: &[f32]) -> bool {
    let bin = |&x: &f32| {
        let x = f64::from(x);
        if x >= 0.5 {
            2
        } else if x < 0.35 {
            0
        } else {
            1
        }
    };
    actual.iter().map(bin).eq(expected.iter().map(bin))
}

fn numerical(actual: &[f32], wanted: &[f32], kind: &str) -> Result<Value> {
    ensure!(actual.len() == wanted.len(), "unexpected stage array shape");
    let mut max = 0.0f64;
    let mut sum = 0.0;
    let mut active_max = 0.0f64;
    let mut active_sum = 0.0;
    let mut active_count = 0usize;
    let mut keep = 0;
    let mut pass = true;
    let floor = f64::from((1e-9f32).ln());
    for (&a, &r) in actual.iter().zip(wanted) {
        ensure!(a.is_finite(), "nonfinite actual stage output");
        let reference = f64::from(r);
        let d = (f64::from(a) - reference).abs();
        max = max.max(d);
        sum += d;
        keep += usize::from(a.to_bits() != r.to_bits());
        if (reference - floor).abs() > 0.05 {
            active_count += 1;
            active_max = active_max.max(d);
            active_sum += d;
        }
        if kind == "logits" {
            pass &= d <= 0.002 + 0.002 * reference.abs();
        }
    }
    let avg = sum / actual.len().max(1) as f64;
    let active_mean = active_sum / active_count.max(1) as f64;
    pass &= match kind {
        "feature" => max < 0.001 && active_max < 0.001 && active_mean < 0.000_01,
        "logits" => avg <= 0.001,
        "probabilities" => max <= 0.001,
        _ => false,
    };
    Ok(
        json!({"pass":pass,"elements":actual.len(),"max_abs":max,"mean_abs":avg,
        "active_max_abs":active_max,"active_mean_abs":active_mean,"bit_differences":keep}),
    )
}

fn pcm_bytes(data: &[f32]) -> Vec<u8> {
    data.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn write_f32(path: &Path, data: &[f32]) -> Result<Value> {
    let bytes = pcm_bytes(data);
    fs::write(path, &bytes)?;
    Ok(json!({"path":path,"bytes":bytes.len(),"sha256":digest(&bytes)}))
}

fn sample_bounds(speech: &[(f64, f64)]) -> Vec<[usize; 2]> {
    let sample = |s: f64| (s * RATE as f64).round_ties_even() as usize;
    speech
        .iter()
        .map(|&(a, b)| [sample(a), sample(b)])
        .collect()
}

fn sample_ranges(plan: &[GigaamVadSegment]) -> Vec<[usize; 2]> {
    plan.iter().map(|s| [s.start, s.end]).collect()
}

fn compare_windows(actual: &Scored, windows: &[Value], out: &Path) -> Result<(bool, Vec<Value>)> {
    let mut pass = true;
    let mut samples = Vec::new();
    for (i, (trace, expected)) in actual.trace.iter().zip(windows).enumerate() {
        let w = trace.window;
        ensure!(
            expected["input_samples"] == json!([w.first, w.last])
                && expected["mel_frames"] == w.mel
                && expected["logit_steps"] == trace.logits.len(),
            "VAD window offsets/shape mismatch"
        );
        let m = local_pcm(&expected["mel"])?;
        let feature = numerical(&trace.mel, &m, "feature")?;
        let mut logit = serde_json::Map::new();
        for lane in ["author", "ort"] {
            let candidate = numerical(
                &trace.logits,
                &local_pcm(&expected[format!("{lane}_logits")])?,
                "logits",
            )?;
            pass &= candidate["pass"] == true;
            logit.insert(lane.into(), candidate);
        }
        pass &= feature["pass"] == true;
        samples.push(json!({"input_samples":[w.first,w.last],"mel_frames":w.mel,
            "logit_steps":trace.logits.len(),"features":feature,"logit_metrics":logit,
            "mel":write_f32(&out.join(format!("w{i:02}.mel.f32le")),&trace.mel)?,
            "logits":write_f32(&out.join(format!("w{i:02}.logits.f32le")),&trace.logits)?}));
    }
    Ok((pass, samples))
}

fn compare_lane(
    probs: &[f32],
    r: &Value,
    speech: &[[usize; 2]],
    segments: &[[usize; 2]],
) -> Result<Value> {
    let want = local_pcm(&r["arrays"]["assembled_probabilities"])?;
    let bins = equal_bins(probs, &want);
    let numerics = numerical(probs, &want, "probabilities")?;
    let exact = r["speech_samples"] == json!(speech) && r["segment_samples"] == json!(segments);
    let pass = numerics["pass"] == true && bins && exact;
    Ok(json!({"pass":pass,"probabilities":numerics,
        "exact_threshold_bins":bins,"exact_sample_boundaries":exact}))
}

fn qualified_row(
    actual: &Scored,
    segments: &[GigaamVadSegment],
    reference: &Value,
    out: &Path,
) -> Result<Value> {
    let windows = reference["windows"]
        .as_array()
        .context("reference windows")?;
    ensure!(
        actual.trace.len() == windows.len(),
        "VAD forward schedule mismatch"
    );
    let n = reference["samples"].as_u64().context("source samples")? as usize;
    let actual_speech =
        segmentation::speech_intervals(&actual.probabilities, n as f64 / RATE as f64);
    let speech_samples = sample_bounds(&actual_speech);
    let segment_samples = sample_ranges(segments);
    let (mut pass, samples) = compare_windows(actual, windows, out)?;
    let mut lanes = serde_json::Map::new();
    for lane in ["author", "ort"] {
        let report = compare_lane(
            &actual.probabilities,
            &reference["results"][lane],
            &speech_samples,
            &segment_samples,
        )?;
        pass &= report["pass"] == true;
        lanes.insert(lane.into(), report);
    }
    Ok(
        json!({"pass":pass,"id":reference["id"],"comparison_batch_size":reference["batch_size"],
        "window_count":actual.trace.len(),"source_samples":n,"speech_seconds":actual_speech,
        "speech_samples":speech_samples,"segment_samples":segment_samples,"windows":samples,
        "lanes":lanes,"probability_asset":write_f32(&out.join("probabilities.f32le"),&actual.probabilities)?}),
    )
}

#[test]
#[ignore = "private predeclared author probability fixtures; model-free"]
fn test_gigaam_vad_pure_matches_all_fixed_author_boundaries() -> Result<()> {
    let input = local_json("GIGASTT_VAD_TEST_PURE")?;
    let cases = input["cases"]
        .as_array()
        .context("missing pure VAD cases")?;
    ensure!(
        cases.len() == 10 && input["model_calls"] == 0,
        "unexpected pure VAD plan"
    );
    for case in cases {
        let probabilities: Vec<f32> =
            serde_json::from_value(case["probabilities_f32_values"].clone())?;
        let bytes = pcm_bytes(&probabilities);
        ensure!(
            case["probabilities_sha256"] == digest(&bytes),
            "incorrect pure VAD bytes for {}",
            case["id"]
        );
        let n = case["samples"]
            .as_u64()
            .context("missing pure source samples")? as usize;

        let intervals = segmentation::speech_intervals(&probabilities, n as f64 / RATE as f64);
        let speech = sample_bounds(&intervals);
        let segments = sample_ranges(&segmentation::segments(&probabilities, n)?);
        ensure!(
            case["speech_sample_intervals"] == json!(speech)
                && case["padded_or_split_sample_intervals"] == json!(segments),
            "pure sample boundaries differ for {}: {speech:?} {segments:?}",
            case["id"]
        );
    }
    eprintln!("All ten author threshold/split/EOF controls exact; 0 model calls");
    Ok(())
}

const IDS: [&str; 11] = [
    "empty",
    "n319",
    "n320",
    "silence_2s",
    "true_net",
    "true_da",
    "ru_short",
    "en_short",
    "ru_long",
    "golos_long",
    "composed_long",
];

fn score_case(
    vad: &GigaamVad,
    reference: &Value,
    id: &str,
    forwards: &mut usize,
) -> Result<(Scored, Vec<GigaamVadSegment>)> {
    let pcm = local_pcm(&reference["pcm"])?;
    ensure!(
        reference["samples"] == pcm.len(),
        "unexpected source sample count"
    );
    let planned = windows(pcm.len()).len();
    ensure!(
        *forwards + planned <= 17,
        "native VAD call budget would be exceeded"
    );
    eprintln!("native VAD case {id}, planned windows {planned}");
    let actual = vad.score(&pcm, None)?;
    let segments = segmentation::segments(&actual.probabilities, pcm.len())?;
    *forwards += actual.trace.len();
    ensure!(*forwards <= 17, "native model call budget exceeded");
    Ok((actual, segments))
}

fn compare_cases(
    vad: &GigaamVad,
    source: &Value,
    rows: &[Value],
    output: &Path,
) -> Result<(Vec<Value>, usize)> {
    let mut results = Vec::new();
    let mut forwards = 0;
    for (reference, id) in rows.iter().zip(IDS) {
        let (actual, segments) = score_case(vad, reference, id, &mut forwards)?;
        let dir = output.join(id);
        fs::create_dir(&dir)?;
        let mut row = qualified_row(&actual, &segments, reference, &dir)?;
        if id == "golos_long" {
            let b1 = dir.join("additional_b1_reference");
            fs::create_dir(&b1)?;
            let extra = qualified_row(&actual, &segments, &source["golos_b1"], &b1)?;
            if extra["pass"] != true {
                row["pass"] = json!(false);
            }
            row["also_exact_b1_comparison"] = extra;
        }
        write_json(dir.join("result.json"), &row)?;
        results.push(row);
    }
    Ok((results, forwards))
}

#[test]
#[ignore = "private fixed VAD native parity; exact local graph and authorized protocol"]
fn test_gigaam_vad_native_matches_fixed_author_oracle() -> Result<()> {
    let source = local_json("GIGASTT_VAD_TEST_ORACLE")?;
    let output = local_env("GIGASTT_VAD_TEST_OUTPUT")?;
    let rows = source["cases"]
        .as_array()
        .context("missing native reference cases")?;
    ensure!(
        rows.len() == IDS.len() && rows.iter().zip(IDS).all(|(r, id)| r["id"] == id),
        "unexpected case order"
    );
    fs::create_dir(&output)?;
    let start = std::time::Instant::now();
    let vad = GigaamVad::load(
        &local_env("GIGASTT_VAD_TEST_GRAPH")?,
        &local_env("GIGASTT_V4_MKL_RUNTIME_DIR")?,
    )?;
    let load_time = start.elapsed().as_secs_f64();
    let (results, forwards) = compare_cases(&vad, &source, rows, &output)?;
    let pass = forwards == 17 && results.iter().all(|r| r["pass"] == true);
    write_json(
        output.join("result.json"),
        &json!({"pass":pass,
        "mode":"fixed_11_native_b1_vad_no_asr","forwards":forwards,"asr_calls":0,"warmup":0,
        "elapsed_seconds":start.elapsed().as_secs_f64(),"startup_seconds":load_time,"cases":results}),
    )?;
    ensure!(
        pass,
        "fixed native VAD parity failed; do not enter ASR phase"
    );
    Ok(())
}
