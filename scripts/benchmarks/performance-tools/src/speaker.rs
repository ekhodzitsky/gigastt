//! Compare seven complete speaker process pairs with frozen protocol limits.
use crate::{lower_hex, number};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use serde_json::Value;

const LIMITS: [(&str, f64); 6] = [
    ("load_seconds", 1.20),
    ("embedding_seconds", 1.20),
    ("offline_seconds", 1.20),
    ("streaming_seconds", 1.20),
    ("rss_kib", 1.10),
    ("peak_rss_kib", 1.10),
];

#[derive(Debug, Serialize)]
pub struct Ratios {
    pub load_seconds: f64,
    pub embedding_seconds: f64,
    pub offline_seconds: f64,
    pub streaming_seconds: f64,
    pub rss_kib: f64,
    pub peak_rss_kib: f64,
}

fn pairs(report: &Value) -> Result<(&[Value], &[Value])> {
    let base = report["base"]
        .as_array()
        .context("missing or invalid speaker revision data: base")?;
    let candidate = report["candidate"]
        .as_array()
        .context("missing or invalid speaker revision data: candidate")?;
    ensure!(
        base.len() == 7 && candidate.len() == 7,
        "require seven complete paired speaker measurements"
    );
    Ok((base, candidate))
}

fn compare_protocol(sample: &Value, reference: &Value) -> Result<()> {
    for key in [
        "model_sha256",
        "fixture_sha256",
        "pool_size",
        "logical_cpus",
    ] {
        ensure!(
            sample.get(key).is_some() && equivalent(&sample[key], &reference[key]),
            "incomparable speaker protocol: {key}"
        );
    }
    ensure!(
        number(&sample["pool_size"], true)? == 4.0 && number(&sample["logical_cpus"], true)? >= 1.0,
        "invalid speaker pool/CPU configuration"
    );
    let model = sample["model_sha256"]
        .as_str()
        .context("missing speaker asset fingerprints")?;
    let fixtures = sample["fixture_sha256"]
        .as_array()
        .context("missing speaker asset fingerprints")?;
    ensure!(
        lower_hex(model, 64)
            && fixtures.len() == 3
            && fixtures
                .iter()
                .all(|fingerprint| fingerprint.as_str().is_some_and(|hash| lower_hex(hash, 64))),
        "missing speaker asset fingerprints"
    );
    Ok(())
}

// JSON integer/float spelling is not part of the Python comparison's identity.
fn equivalent(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(a), Value::Number(b)) => {
            a == b
                || (a.is_f64() || b.is_f64())
                    && exact_number(a)
                        .zip(exact_number(b))
                        .is_some_and(|(x, y)| x == y)
        }
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| equivalent(x, y))
        }
        _ => a == b,
    }
}

fn exact_number(value: &serde_json::Number) -> Option<f64> {
    // Avoid comparing distinct large integer values after a lossy f64 cast.
    const LIMIT: u64 = 9_007_199_254_740_992;
    if let Some(integer) = value.as_u64() {
        (integer <= LIMIT).then_some(integer as f64)
    } else if let Some(integer) = value.as_i64() {
        (integer.unsigned_abs() <= LIMIT).then_some(integer as f64)
    } else {
        value.as_f64()
    }
}

fn validate_embeddings(sample: &Value, reference: &Value) -> Result<()> {
    let vectors = sample["embeddings"]
        .as_array()
        .context("missing speaker embeddings")?;
    let expected = reference["embeddings"]
        .as_array()
        .context("missing speaker embeddings")?;
    ensure!(
        vectors.len() == 3 && expected.len() == 3,
        "missing speaker embeddings"
    );
    for (vector, reference) in vectors.iter().zip(expected) {
        let actual = vector.as_array().context("missing speaker embeddings")?;
        let expected = reference.as_array().context("missing speaker embeddings")?;
        ensure!(
            actual.len() == 256 && expected.len() == 256,
            "missing speaker embeddings"
        );
        for (a, b) in actual.iter().zip(expected) {
            ensure!(
                (number(a, false)? - number(b, false)?).abs() < 0.001,
                "speaker embedding quality regression"
            );
        }
    }
    Ok(())
}

fn validate_turns(sample: &Value, reference: &Value, key: &str) -> Result<()> {
    let turns = sample[key]
        .as_array()
        .with_context(|| format!("speaker quality changed: {key}"))?;
    ensure!(
        !turns.is_empty() && equivalent(&sample[key], &reference[key]),
        "speaker quality changed: {key}"
    );
    for turn in turns {
        let fields = turn.as_array().context("invalid speaker turn")?;
        let [start, end, speaker] = fields.as_slice() else {
            anyhow::bail!("invalid speaker turn");
        };
        let start = number(start, false)?;
        ensure!(
            start >= 0.0 && number(end, false)? > start && number(speaker, false)? >= 0.0,
            "invalid speaker turn"
        );
    }
    Ok(())
}

fn validate_measurement(sample: &Value, reference: &Value) -> Result<()> {
    for (key, _) in LIMITS {
        number(&sample[key], true)?;
    }
    ensure!(
        number(&sample["peak_rss_kib"], true)? >= number(&sample["rss_kib"], true)?,
        "peak RSS below current RSS"
    );
    compare_protocol(sample, reference)?;
    validate_embeddings(sample, reference)?;
    validate_turns(sample, reference, "offline_turns")?;
    validate_turns(sample, reference, "streaming_turns")
}

fn median_ratio(base: &[Value], candidate: &[Value], key: &str) -> Result<f64> {
    let mut ratios = Vec::with_capacity(7);
    for (a, b) in base.iter().zip(candidate) {
        let ratio = number(&b[key], true)? / number(&a[key], true)?;
        ratios.push(ratio);
    }
    ratios.sort_by(f64::total_cmp);
    Ok(ratios[3])
}

/// Fail if any pair is invalid, quality differs, or median ratio exceeds its limit.
pub fn check_speaker_revisions(report: &Value) -> Result<Ratios> {
    let (base, candidate) = pairs(report)?;
    for sample in base.iter().chain(candidate) {
        validate_measurement(sample, &base[0])?;
    }
    let mut ratios = [0.0; 6];
    let mut failures = Vec::new();
    for (i, (key, limit)) in LIMITS.into_iter().enumerate() {
        let ratio = median_ratio(base, candidate, key)?;
        ratios[i] = ratio;
        if ratio > limit {
            failures.push(format!("{key}: {ratio:.3}x (limit {limit:.2}x)"));
        }
    }
    ensure!(
        failures.is_empty(),
        "speaker revision regressions: {}",
        failures.join(", ")
    );
    let [
        load_seconds,
        embedding_seconds,
        offline_seconds,
        streaming_seconds,
        rss_kib,
        peak_rss_kib,
    ] = ratios;
    Ok(Ratios {
        load_seconds,
        embedding_seconds,
        offline_seconds,
        streaming_seconds,
        rss_kib,
        peak_rss_kib,
    })
}
