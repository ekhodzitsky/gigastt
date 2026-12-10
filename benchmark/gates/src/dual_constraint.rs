//! Preserve the archived dual-constraint gate, including tolerances and report order.
use anyhow::{Context, Result, ensure};
use serde_json::{Map, Value};

const BEST: &str = "warm_rtf_long40_best";
const MEAN: &str = "warm_rtf_long40_mean";

/// The original gate accepts both wrapped and unwrapped metric documents.
struct Metrics<'a>(&'a Map<String, Value>);

impl<'a> Metrics<'a> {
    fn new(doc: &'a Value) -> Result<Self> {
        let metrics = doc.get("metrics").unwrap_or(doc);
        Ok(Self(
            metrics.as_object().context("metrics must be an object")?,
        ))
    }

    fn number(&self, key: &str) -> Result<Option<f64>> {
        let Some(value) = self.0.get(key).filter(|value| !value.is_null()) else {
            return Ok(None);
        };
        let number = match value {
            Value::Number(number) => number.as_f64(),
            Value::String(text) => text.trim().parse::<f64>().ok(),
            Value::Bool(flag) => Some(if *flag { 1.0 } else { 0.0 }),
            _ => None,
        }
        .with_context(|| format!("invalid metric {key}"))?;
        ensure!(number.is_finite(), "nonfinite metric {key}");
        Ok(Some(number))
    }

    fn default_number(&self, key: &str, default: f64) -> Result<f64> {
        Ok(self
            .number(key)?
            .filter(|number| *number != 0.0)
            .unwrap_or(default))
    }

    fn texts(&self) -> Result<&[Value]> {
        match self.0.get("fixture_texts") {
            None | Some(Value::Null) => Ok(&[]),
            Some(value) => value
                .as_array()
                .map(Vec::as_slice)
                .context("fixture_texts must be an array"),
        }
    }
}

/// Return the list of failure reasons (empty means pass).
pub fn compare(freeze: &Value, post: &Value) -> Result<Vec<String>> {
    let f = Metrics::new(freeze)?;
    let p = Metrics::new(post)?;
    let mut failures = Vec::new();
    quality(&f, &p, &mut failures)?;
    ram(&f, &p, &mut failures)?;
    primary_rtf(&f, &p, &mut failures)?;
    secondary(&f, &p, &mut failures)?;
    protocol(freeze, post, &mut failures);
    Ok(failures)
}

fn quality(f: &Metrics<'_>, p: &Metrics<'_>, failures: &mut Vec<String>) -> Result<()> {
    let f_texts = f.texts()?;
    let p_texts = p.texts()?;
    if f_texts.is_empty() {
        return Ok(());
    }
    if p_texts.is_empty() {
        failures.push("quality: post missing fixture_texts".into());
    } else if f_texts.len() != p_texts.len() {
        failures.push(format!(
            "quality: fixture count mismatch freeze={} post={}",
            f_texts.len(),
            p_texts.len()
        ));
    } else if let Some(i) = f_texts.iter().zip(p_texts).position(|(a, b)| a != b) {
        failures.push(format!(
            "quality: fixture[{i}] transcript differs from freeze"
        ));
    }
    Ok(())
}

fn ram(f: &Metrics<'_>, p: &Metrics<'_>, failures: &mut Vec<String>) -> Result<()> {
    for (key, label) in [
        ("rss_mb_after_decode_pool1", "RSS@decode pool1"),
        ("rss_mb_after_ready_pool1", "RSS@ready pool1"),
        ("resident_mb_pool1_footprint", "resident footprint pool1"),
    ] {
        if let (Some(fv), Some(pv)) = (f.number(key)?, p.number(key)?)
            && pv > fv * 1.02 + 1.0
        {
            failures.push(format!(
                "ram: {label} regressed {} > freeze {}",
                number(pv),
                number(fv)
            ));
        }
    }
    Ok(())
}

fn primary_rtf(f: &Metrics<'_>, p: &Metrics<'_>, failures: &mut Vec<String>) -> Result<()> {
    if let (Some(f_best), Some(p_best)) = (f.number(BEST)?, p.number(BEST)?) {
        if p_best >= f_best {
            failures.push(format!(
                "rtf: primary long40 BEST not strictly improved ({} >= freeze {})",
                number(p_best),
                number(f_best)
            ));
        }
        let bar = f.default_number("competitive_bar_rtf", 0.030)?;
        if p_best > bar {
            failures.push(format!(
                "rtf: competitive bar missed ({} > {})",
                number(p_best),
                number(bar)
            ));
        }
    } else {
        failures.push("rtf: missing warm_rtf_long40_best on freeze or post".into());
    }
    if let (Some(f_mean), Some(p_mean)) = (f.number(MEAN)?, p.number(MEAN)?)
        && p_mean > f_mean * 1.02 + 0.001
    {
        failures.push(format!(
            "rtf: primary long40 MEAN regressed ({} > freeze {} + noise)",
            number(p_mean),
            number(f_mean)
        ));
    }
    Ok(())
}

fn secondary(f: &Metrics<'_>, p: &Metrics<'_>, failures: &mut Vec<String>) -> Result<()> {
    let cold = "cold_start_sec_pool1";
    if let (Some(f_cs), Some(p_cs)) = (f.number(cold)?, p.number(cold)?)
        && p_cs > f_cs * 1.15 + 0.25
    {
        failures.push(format!(
            "cold-start: regressed {}s > freeze {}s",
            number(p_cs),
            number(f_cs)
        ));
    }
    let short = "warm_rtf_short_fixtures_mean";
    if let (Some(f_sm), Some(p_sm)) = (f.number(short)?, p.number(short)?)
        && p_sm > f_sm * 1.10 + 0.002
    {
        failures.push(format!(
            "rtf: short-fixture mean regressed beyond noise ({} vs freeze {})",
            number(p_sm),
            number(f_sm)
        ));
    }
    Ok(())
}

fn protocol(freeze: &Value, post: &Value, failures: &mut Vec<String>) {
    let f_proto = freeze.get("protocol").and_then(Value::as_object);
    let p_proto = post.get("protocol").and_then(Value::as_object);
    if let (Some(f), Some(p)) = (f_proto, p_proto) {
        for key in ["batches", "rss_sample_point", "pool_size", "model_variant"] {
            if let (Some(a), Some(b)) = (f.get(key), p.get(key))
                && !values_equal(a, b)
            {
                failures.push(format!(
                    "protocol: {key} mismatch freeze={} post={}",
                    repr(a),
                    repr(b)
                ));
            }
        }
    }
}

fn values_equal(a: &Value, b: &Value) -> bool {
    if a == b {
        return true;
    }
    let (Some(a), Some(b)) = (a.as_number(), b.as_number()) else {
        return false;
    };
    // JSON's small integer and floating-point protocol fields are equivalent
    // in the original gate. Never collapse distinct large integers via f64.
    if a.is_f64() == b.is_f64() {
        return false;
    }
    let (integer, float) = if a.is_f64() { (b, a) } else { (a, b) };
    let Some(integer) = integer.as_f64() else {
        return false;
    };
    integer.abs() <= 9_007_199_254_740_991.0 && Some(integer) == float.as_f64()
}

/// Aspirational stretch status is reported, never treated as a gate.
pub fn stretch_note(freeze: &Value, post: &Value) -> Result<String> {
    let f = Metrics::new(freeze)?;
    let p = Metrics::new(post)?;
    let bar = f.default_number("competitive_bar_rtf", 0.030)?;
    let lo = f.default_number("stretch_rtf_lo", 0.015)?;
    let hi = f.default_number("stretch_rtf_hi", 0.020)?;
    let Some(rtf) = p.number(BEST)? else {
        return Ok("stretch: no post RTF".into());
    };
    let stretch = if lo <= rtf && rtf <= hi {
        format!(
            "stretch: met ({} within [{}, {}])",
            number(rtf),
            number(lo),
            number(hi)
        )
    } else {
        format!(
            "stretch: open — post long40 BEST={} vs target [{}, {}]; no axis was regressed to chase stretch (dual-constraint holds).",
            number(rtf),
            number(lo),
            number(hi)
        )
    };
    let competitive = if rtf <= bar {
        format!(
            "competitive: met (post BEST {} ≤ {})",
            number(rtf),
            number(bar)
        )
    } else {
        format!(
            "competitive: open (post BEST {} > {})",
            number(rtf),
            number(bar)
        )
    };
    Ok(format!("{stretch} {competitive}"))
}

/// Preserve the existing CLI diagnostic for a passing report.
pub fn pass_note(post: &Value) -> Result<String> {
    let p = Metrics::new(post)?;
    Ok(format!(
        "PASS dual-constraint gate: long40 BEST={} MEAN={} RSS@decode={} quality=ok competitive_absolute",
        display(p.0.get(BEST)),
        display(p.0.get(MEAN)),
        display(p.0.get("rss_mb_after_decode_pool1"))
    ))
}

// Python renders numeric comparisons as floats, including integral values.
fn number(value: f64) -> String {
    let text = format!("{value:?}");
    let Some((base, exponent)) = text.split_once('e') else {
        return text;
    };
    if let Ok(power) = exponent.parse::<i32>() {
        return format!("{base}e{power:+03}");
    }
    text
}

fn display(value: Option<&Value>) -> String {
    match value {
        None | Some(Value::Null) => "None".into(),
        Some(Value::String(text)) => text.clone(),
        Some(other) => repr(other),
    }
}

fn repr(value: &Value) -> String {
    match value {
        Value::Null => "None".into(),
        Value::Bool(flag) => {
            if *flag {
                "True".into()
            } else {
                "False".into()
            }
        }
        Value::Number(n) if n.is_f64() => n.as_f64().map(number).unwrap_or_else(|| n.to_string()),
        Value::String(s) => {
            let quote = if s.contains('\'') && !s.contains('"') {
                '"'
            } else {
                '\''
            };
            let escaped = s
                .replace('\\', "\\\\")
                .replace(quote, &format!("\\{quote}"));
            format!("{quote}{escaped}{quote}")
        }
        other => other.to_string(),
    }
}
