//! Preserve the seven-pair control/outcome rules and their nominal median interval.

use crate::{LIMIT, PAIR_COUNT};
use anyhow::{Result, ensure};
use serde_json::{Value, json};

pub fn positive(value: f64) -> Result<f64> {
    ensure!(
        value.is_finite() && value > 0.0,
        "invalid positive measurement: {value}"
    );
    Ok(value)
}

pub fn summarize(pairs: &[(f64, f64)]) -> Result<Value> {
    ensure!(pairs.len() == PAIR_COUNT, "incomplete paired measurement");
    let mut ratios = Vec::new();
    for (a, b) in pairs {
        let ratio = positive(*b)? / positive(*a)?;
        ensure!(ratio.is_finite(), "invalid paired ratio");
        ratios.push(ratio);
    }
    let mut sorted = ratios.clone();
    sorted.sort_by(f64::total_cmp);
    // Seven independent pairs give a distribution-free median interval with
    // nominal coverage 98.4375%; hosted-runner independence is not established.
    Ok(json!({"ratios":ratios,"median_ratio":sorted[PAIR_COUNT/2],
        "median_interval":[sorted[0],sorted[PAIR_COUNT-1]]}))
}

pub fn assess(controls: &[(f64, f64)], comparison: &[(f64, f64)]) -> Result<Value> {
    let aa = summarize(controls)?;
    let ab = summarize(comparison)?;
    let low = number(&aa["median_interval"][0])?;
    let high = number(&aa["median_interval"][1])?;
    let outcome = if low < 1.0 - LIMIT || high > 1.0 + LIMIT {
        "unstable_control"
    } else if number(&ab["median_interval"][0])? > 1.0 + LIMIT {
        "regression"
    } else if number(&ab["median_interval"][1])? > 1.0 + LIMIT {
        "inconclusive"
    } else {
        "within_limit"
    };
    Ok(json!({"aa":aa,"ab":ab,"outcome":outcome}))
}

pub(super) fn number(value: &Value) -> Result<f64> {
    positive(
        value
            .as_f64()
            .ok_or_else(|| anyhow::anyhow!("invalid positive measurement: {value}"))?,
    )
}
