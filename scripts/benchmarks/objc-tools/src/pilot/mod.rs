//! Fixed A/B and A/A diagnostic schedule and conservative range classification.
use crate::{MODES, ROLES, median, timing, valid_sha};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub mod cache;

pub const ROUNDS: usize = 7;
pub const REPEATED_LOADS: usize = 5;
pub const LIMIT: f64 = 1.05;
pub const GROUPS: [&str; 2] = ["ab", "aa"];
pub const ARMS: [&str; 4] = ["ab_base", "ab_candidate", "aa_base", "aa_candidate"];

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Row {
    pub phase: &'static str,
    pub index: usize,
    pub group: &'static str,
    pub arm: &'static str,
}

impl Row {
    pub fn name(&self) -> String {
        format!("{}_{}", self.group, self.arm)
    }
}

pub fn schedule() -> Vec<Row> {
    let mut rows = Vec::new();
    for phase in MODES.into_iter().chain(["key"]) {
        for index in 0..ROUNDS {
            let mut groups = GROUPS;
            let mut arms = ROLES;
            if index % 2 != 0 {
                groups.reverse();
                arms.reverse();
            }
            for group in groups {
                for arm in arms {
                    rows.push(Row {
                        phase,
                        index,
                        group,
                        arm,
                    });
                }
            }
        }
    }
    rows
}

fn validate_identity(report: &Value) -> Result<()> {
    let binaries = report["binary_sha256"]
        .as_object()
        .context("missing executable hashes")?;
    ensure!(
        ARMS.iter().all(|name| binaries.contains_key(*name)) && binaries.values().all(valid_sha),
        "invalid executable hash"
    );
    ensure!(
        binaries["aa_base"] == binaries["aa_candidate"]
            && binaries["aa_base"] == binaries["ab_base"],
        "A/A executable identity mismatch"
    );
    validate_cache_identity(report)
}

fn validate_cache_identity(report: &Value) -> Result<()> {
    let before = report["cache_before"]
        .as_object()
        .context("missing cache snapshots")?;
    let after = report["cache_after"]
        .as_object()
        .context("missing cache snapshots")?;
    for arm in ARMS {
        ensure!(
            before.contains_key(arm)
                && after.contains_key(arm)
                && before[arm] == after[arm]
                && before[arm].get("content").is_some()
                && before[arm].get("identity").is_some(),
            "cache changed during measurement: {arm}"
        );
    }
    ensure!(
        before["aa_base"].get("content").is_some()
            && before["aa_base"]["content"] == before["aa_candidate"]["content"]
            && before["aa_base"]["content"] == before["ab_base"]["content"],
        "A/A cache content mismatch"
    );
    ensure!(
        before["aa_base"]["identity"].get(".").is_some()
            && before["aa_candidate"]["identity"].get(".").is_some()
            && before["aa_base"]["identity"]["."] != before["aa_candidate"]["identity"]["."],
        "A/A requires distinct copied caches"
    );
    Ok(())
}

fn rows(report: &Value) -> Result<BTreeMap<Row, &Value>> {
    let ordered = schedule();
    let actual = report["samples"]
        .as_array()
        .context("missing pilot samples")?;
    ensure!(
        ordered.len() == actual.len(),
        "missing, duplicated or reordered pilot rounds"
    );
    let mut rows = BTreeMap::new();
    for (expected, row) in ordered.into_iter().zip(actual) {
        ensure!(
            row["phase"] == expected.phase
                && row["round"].as_u64() == Some(expected.index as u64)
                && row["group"] == expected.group
                && row["arm"] == expected.arm,
            "missing, duplicated or reordered pilot rounds"
        );
        ensure!(
            row["binary_sha256"] == report["binary_sha256"][expected.name()],
            "sample executable changed"
        );
        rows.insert(expected, &row["data"]);
    }
    Ok(rows)
}

fn summarize(pairs: &[(f64, f64)]) -> Result<Value> {
    let ratios = pairs
        .iter()
        .map(|(base, candidate)| candidate / base)
        .collect::<Vec<_>>();
    let min = ratios
        .iter()
        .copied()
        .min_by(f64::total_cmp)
        .context("missing pilot ratios")?;
    let max = ratios
        .iter()
        .copied()
        .max_by(f64::total_cmp)
        .context("missing pilot ratios")?;
    let base = pairs.iter().map(|(base, _)| *base).collect::<Vec<_>>();
    let candidate = pairs
        .iter()
        .map(|(_, candidate)| *candidate)
        .collect::<Vec<_>>();
    Ok(
        json!({"paired_ratios":ratios,"median_ratio":median(&ratios)?,"range_ratio":[min,max],
        "median_base_seconds":median(&base)?,"median_candidate_seconds":median(&candidate)?}),
    )
}

fn samples(
    rows: &BTreeMap<Row, &Value>,
    phase: &'static str,
    group: &'static str,
    metric: impl Fn(&Value) -> Result<f64>,
) -> Result<Value> {
    let mut pairs = Vec::new();
    for index in 0..ROUNDS {
        let base = rows
            .get(&Row {
                phase,
                index,
                group,
                arm: "base",
            })
            .context("missing base pilot row")?;
        let candidate = rows
            .get(&Row {
                phase,
                index,
                group,
                arm: "candidate",
            })
            .context("missing candidate pilot row")?;
        pairs.push((metric(base)?, metric(candidate)?));
    }
    summarize(&pairs)
}

fn load_metric(value: &Value, first: bool) -> Result<f64> {
    let timings = value["load_seconds"]
        .as_array()
        .context("missing repeated loads")?;
    ensure!(
        timings.len() == REPEATED_LOADS + 1,
        "missing repeated loads"
    );
    let timings = timings.iter().map(timing).collect::<Result<Vec<_>>>()?;
    if first {
        Ok(timings[0])
    } else {
        median(&timings[1..])
    }
}

fn all_metrics(rows: &BTreeMap<Row, &Value>) -> Result<Value> {
    let mut result = json!({});
    for group in GROUPS {
        let mut metrics = json!({});
        for mode in MODES {
            metrics[format!("{mode}/first")] =
                samples(rows, mode, group, |value| load_metric(value, true))?;
            metrics[format!("{mode}/repeated_median")] =
                samples(rows, mode, group, |value| load_metric(value, false))?;
        }
        for metric in ["key_seconds", "meta_seconds"] {
            metrics[metric] = samples(rows, "key", group, |value| timing(&value[metric]))?;
        }
        result[group] = metrics;
    }
    Ok(result)
}

fn classification(aa: &Value, ab: &Value, cache_equal: bool) -> Result<(&'static str, usize)> {
    let aa_low = timing(&aa["range_ratio"][0])?;
    let aa_high = timing(&aa["range_ratio"][1])?;
    let ab_low = timing(&ab["range_ratio"][0])?;
    let ab_high = timing(&ab["range_ratio"][1])?;
    let mut accepted = 0;
    for value in aa["paired_ratios"]
        .as_array()
        .context("missing control ratios")?
    {
        if (1.0 / LIMIT..=LIMIT).contains(&timing(value)?) {
            accepted += 1;
        }
    }
    let result = if aa_low < 1.0 / LIMIT || aa_high > LIMIT {
        "unstable_control"
    } else if !cache_equal {
        "different_ab_caches"
    } else if ab_low > LIMIT {
        "regression"
    } else if ab_high > LIMIT {
        "inconclusive"
    } else {
        "within_limit"
    };
    Ok((result, accepted))
}

pub fn validate(report: &Value) -> Result<Value> {
    let rows = rows(report)?;
    validate_identity(report)?;
    let metrics = all_metrics(&rows)?;
    let before = &report["cache_before"];
    let cache_equal = before["ab_base"]["content"] == before["ab_candidate"]["content"];
    let mut qualification = json!({});
    let mut control = json!({});
    for (name, ab) in metrics["ab"].as_object().context("missing A/B metrics")? {
        let (value, accepted) = classification(&metrics["aa"][name], ab, cache_equal)?;
        qualification[name] = json!(value);
        control[name] = json!(accepted);
    }
    Ok(
        json!({"metrics":metrics,"qualification":qualification,"control_pairs_within_limit":control,
        "qualification_note":"Conservative range diagnostic; independence is unproven. No change to the required revision gate.",
        "ab_cache_content_equal":cache_equal}),
    )
}
