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

pub(in crate::inference::v4) fn local_json(path: &Path) -> Result<Value> {
    serde_json::from_slice(&fs::read(path)?).context("parse local oracle")
}

pub(in crate::inference::v4) fn local_pcm(asset: &Value) -> Result<Vec<f32>> {
    let path = Path::new(
        asset["path"]
            .as_str()
            .context("missing float32 asset path")?,
    );
    let bytes = fs::read(path)?;
    ensure!(
        asset["bytes"].as_u64() == Some(bytes.len() as u64),
        "float32 asset size"
    );
    let mut h = crate::sha256::Sha256::new();
    h.update(&bytes);
    ensure!(
        asset["sha256"].as_str() == Some(crate::sha256::hex_lower(&h.finalize()).as_str()),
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
    actual.len() == expected.len()
        && actual.iter().zip(expected).all(|(&a, &b)| {
            let bin = |x: f32| {
                let x = f64::from(x);
                if x >= 0.5 {
                    2
                } else if x < 0.35 {
                    0
                } else {
                    1
                }
            };
            bin(a) == bin(b)
        })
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

fn write_f32(path: &Path, data: &[f32]) -> Result<Value> {
    let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
    fs::write(path, &bytes)?;
    let mut h = crate::sha256::Sha256::new();
    h.update(&bytes);
    Ok(json!({"path":path,"bytes":bytes.len(),"sha256":crate::sha256::hex_lower(&h.finalize())}))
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
    let speech_samples: Vec<_> = actual_speech
        .iter()
        .map(|(s, e)| {
            [
                (s * RATE as f64).round_ties_even() as usize,
                (e * RATE as f64).round_ties_even() as usize,
            ]
        })
        .collect();
    let segment_samples: Vec<_> = segments.iter().map(|s| [s.start, s.end]).collect();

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
    let mut lanes = serde_json::Map::new();
    for lane in ["author", "ort"] {
        let r = &reference["results"][lane];
        let want = local_pcm(&r["arrays"]["assembled_probabilities"])?;
        let bins = equal_bins(&actual.probabilities, &want);
        let numerics = numerical(&actual.probabilities, &want, "probabilities")?;
        let exact = r["speech_samples"] == json!(speech_samples)
            && r["segment_samples"] == json!(segment_samples);
        let metrics_pass = numerics["pass"] == true && bins && exact;
        pass &= metrics_pass;
        lanes.insert(
            lane.into(),
            json!({"pass":metrics_pass,
            "probabilities":numerics,"exact_threshold_bins":bins,"exact_sample_boundaries":exact}),
        );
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
    let input = local_json(&local_env("GIGASTT_VAD_TEST_PURE")?)?;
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
        let mut hash = crate::sha256::Sha256::new();
        for sample in &probabilities {
            hash.update(&sample.to_le_bytes());
        }
        ensure!(
            case["probabilities_sha256"] == crate::sha256::hex_lower(&hash.finalize()),
            "incorrect pure VAD bytes for {}",
            case["id"]
        );
        let n = case["samples"]
            .as_u64()
            .context("missing pure source samples")? as usize;
        let speech: Vec<_> = segmentation::speech_intervals(&probabilities, n as f64 / RATE as f64)
            .into_iter()
            .map(|(a, b)| {
                [
                    (a * RATE as f64).round_ties_even() as usize,
                    (b * RATE as f64).round_ties_even() as usize,
                ]
            })
            .collect();
        let segments: Vec<_> = segmentation::segments(&probabilities, n)?
            .into_iter()
            .map(|s| [s.start, s.end])
            .collect();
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

#[test]
#[ignore = "private fixed VAD native parity; exact local graph and authorized protocol"]
fn test_gigaam_vad_native_matches_fixed_author_oracle() -> Result<()> {
    let source = local_json(&local_env("GIGASTT_VAD_TEST_ORACLE")?)?;
    let output = local_env("GIGASTT_VAD_TEST_OUTPUT")?;
    let rows = source["cases"]
        .as_array()
        .context("missing native reference cases")?;
    let ids = [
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
    ensure!(
        rows.len() == ids.len() && rows.iter().zip(ids).all(|(r, id)| r["id"] == id),
        "unexpected case order"
    );
    fs::create_dir(&output)?;
    let start = std::time::Instant::now();
    let vad = GigaamVad::load(
        &local_env("GIGASTT_VAD_TEST_GRAPH")?,
        &local_env("GIGASTT_V4_MKL_RUNTIME_DIR")?,
    )?;
    let load_time = start.elapsed().as_secs_f64();
    let mut results = Vec::new();
    let mut forwards = 0;
    for (reference, id) in rows.iter().zip(ids) {
        let pcm = local_pcm(&reference["pcm"])?;
        ensure!(
            reference["samples"] == pcm.len(),
            "unexpected source sample count"
        );
        ensure!(
            forwards + windows(pcm.len()).len() <= 17,
            "native VAD call budget would be exceeded"
        );
        eprintln!(
            "native VAD case {id}, planned windows {}",
            windows(pcm.len()).len()
        );
        let actual = vad.score(&pcm, None)?;
        let segments = segmentation::segments(&actual.probabilities, pcm.len())?;
        forwards += actual.trace.len();
        ensure!(forwards <= 17, "native model call budget exceeded");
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
        fs::write(dir.join("result.json"), serde_json::to_vec_pretty(&row)?)?;
        results.push(row);
    }
    let pass = forwards == 17 && results.iter().all(|r| r["pass"] == true);
    fs::write(
        output.join("result.json"),
        serde_json::to_vec_pretty(&json!({"pass":pass,
        "mode":"fixed_11_native_b1_vad_no_asr","forwards":forwards,"asr_calls":0,"warmup":0,
        "elapsed_seconds":start.elapsed().as_secs_f64(),"startup_seconds":load_time,"cases":results}))?,
    )?;
    ensure!(
        pass,
        "fixed native VAD parity failed; do not enter ASR phase"
    );
    Ok(())
}
