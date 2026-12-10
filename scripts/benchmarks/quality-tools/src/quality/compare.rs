//! Reject incomplete measurements, regressions or mismatched approval models.
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::collections::BTreeSet;

#[derive(Clone, Copy)]
struct Limits {
    size: f64,
    rss: f64,
}

pub fn compare(report: &Value, release: &Value) -> Result<Vec<String>> {
    let cases = report["cases"]
        .as_array()
        .context("expected all seven frozen long-form cases")?;
    ensure!(
        report["schema"].as_u64() == Some(1) && cases.len() == 7,
        "expected all seven frozen long-form cases"
    );
    let limits = limits(report, release)?;
    let mut failures = Vec::new();
    let mut totals = [[0u64; 3]; 2];
    let mut ids = BTreeSet::new();
    for case in cases {
        let id = case["id"].as_str().context("missing case id")?;
        ensure!(ids.insert(id), "duplicate case");
        let (baseline, candidate) = measurements(case)?;
        check_case(id, baseline, candidate, (&limits, &mut failures))?;
        for (arm, samples) in [baseline, candidate].into_iter().enumerate() {
            for (index, sample) in samples.iter().enumerate() {
                totals[arm][index] = totals[arm][index]
                    .checked_add(nonnegative(sample, "edits")?)
                    .context("edit count overflow")?;
            }
        }
    }
    if totals[1].iter().zip(totals[0]).any(|(c, b)| *c > b) {
        failures.push("aggregate word error rate increased".to_owned());
    }
    let base_size = positive(&report["models"]["baseline"], "encoder_bytes")?;
    let candidate_size = positive(&report["models"]["candidate"], "encoder_bytes")?;
    if candidate_size > limits.size * base_size {
        failures.push(format!("encoder size exceeds {}x", limits.size));
    }
    Ok(failures)
}

fn limits(report: &Value, release: &Value) -> Result<Limits> {
    let default = Limits {
        size: 1.10,
        rss: 1.10,
    };
    let Some(head) = report["head"].as_str() else {
        return Ok(default);
    };
    let transition = &release["resource_transition"];
    let pair = &transition["encoder_pairs"][head];
    if !pair.is_object() {
        return Ok(default);
    }
    let name = format!("v3_{head}_encoder_int8.onnx");
    let matches = ["baseline", "candidate"]
        .iter()
        .all(|arm| pair[*arm].is_string() && report["models"][*arm]["files"][&name] == pair[*arm]);
    if !matches {
        return Ok(default);
    }
    Ok(Limits {
        size: positive(transition, "max_encoder_ratio")?,
        rss: positive(transition, "max_peak_rss_ratio")?,
    })
}

fn measurements(case: &Value) -> Result<(&[Value], &[Value])> {
    let baseline = case["baseline"]
        .as_array()
        .context("expected one cold and two warm measurements")?;
    let candidate = case["candidate"]
        .as_array()
        .context("expected one cold and two warm measurements")?;
    for arm in [baseline, candidate] {
        ensure!(
            arm.len() == 3,
            "expected one cold and two warm measurements"
        );
        for sample in arm {
            for key in ["wall_seconds", "peak_rss_kib", "reference_words"] {
                positive(sample, key)?;
            }
            for key in ["edits", "deletion_runs", "words_in_deletion_runs"] {
                nonnegative(sample, key)?;
            }
        }
    }
    Ok((baseline, candidate))
}

fn check_case(
    id: &str,
    baseline: &[Value],
    candidate: &[Value],
    context: (&Limits, &mut Vec<String>),
) -> Result<()> {
    let (limits, failures) = context;
    for (b, c) in baseline.iter().zip(candidate) {
        ensure!(
            positive(b, "reference_words")? == positive(c, "reference_words")?,
            "reference mismatch"
        );
        for key in ["deletion_runs", "words_in_deletion_runs"] {
            let b = nonnegative(b, key)?;
            let c = nonnegative(c, key)?;
            if c > b {
                failures.push(format!("{id}: {key} {b} -> {c}"));
            }
        }
    }
    for (key, warm, cold) in [
        ("wall_seconds", 1.05, 1.10),
        ("peak_rss_kib", limits.rss, limits.rss),
    ] {
        let ratio = |i: usize| -> Result<f64> {
            Ok(positive(&candidate[i], key)? / positive(&baseline[i], key)?)
        };
        let median = (ratio(1)? + ratio(2)?) / 2.0;
        if median > warm {
            failures.push(format!("{id}: warm {key} {median:.3}x > {warm}x"));
        }
        if ratio(0)? > cold {
            failures.push(format!("{id}: cold {key} exceeds {cold}x"));
        }
    }
    Ok(())
}

fn positive(sample: &Value, key: &str) -> Result<f64> {
    let value = sample[key]
        .as_f64()
        .with_context(|| format!("invalid {key}"))?;
    ensure!(value.is_finite() && value > 0.0, "invalid {key}");
    Ok(value)
}

fn nonnegative(sample: &Value, key: &str) -> Result<u64> {
    sample[key]
        .as_u64()
        .with_context(|| format!("invalid {key}"))
}
