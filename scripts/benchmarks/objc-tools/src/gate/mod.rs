//! Required gate, separate from the diagnostic-only pilot.
use crate::{MODES, ROLES, median, timing, valid_sha};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

mod driver;
pub use driver::{GateArgs, run};

#[derive(Debug, Eq, PartialEq, Ord, PartialOrd)]
struct Dependency {
    name: String,
    version: String,
    source: String,
    checksum: String,
}

fn dependencies(lock: &str) -> Result<Vec<Dependency>> {
    let lock = toml::from_str::<toml::Value>(lock)?;
    let packages = lock
        .get("package")
        .and_then(toml::Value::as_array)
        .context("missing lock packages")?;
    let mut values = Vec::new();
    for package in packages {
        let name = package
            .get("name")
            .and_then(toml::Value::as_str)
            .context("missing package name")?;
        if !name.starts_with("objc2") {
            continue;
        }
        let part = |key: &str, default: &str| -> Result<String> {
            match package.get(key) {
                None => Ok(default.to_owned()),
                Some(value) => Ok(value
                    .as_str()
                    .with_context(|| format!("invalid lock {key}"))?
                    .to_owned()),
            }
        };
        let version = part("version", "")?;
        ensure!(!version.is_empty(), "missing package version");
        values.push(Dependency {
            name: name.to_owned(),
            version,
            source: part("source", "")?,
            checksum: part("checksum", "")?,
        });
    }
    values.sort();
    Ok(values)
}

pub fn affected_inputs(base_lock: &str, candidate_lock: &str, paths: &str) -> Result<bool> {
    Ok(dependencies(base_lock)? != dependencies(candidate_lock)?
        || paths.lines().any(|path| !path.contains("/tests")))
}

pub fn affected(root: &std::path::Path, base: &str, candidate: &str) -> Result<bool> {
    use gigastt_revision_tools::git;
    let before = git(root, &["show", &format!("{base}:Cargo.lock")])?;
    let after = git(root, &["show", &format!("{candidate}:Cargo.lock")])?;
    let paths = git(
        root,
        &[
            "diff",
            "--name-only",
            base,
            candidate,
            "--",
            "crates/gigastt-core/src/runtime/coreml",
        ],
    )?;
    affected_inputs(&before, &after, &paths)
}

fn validate_outputs(data: &Value, expected: &Value) -> Result<()> {
    ensure!(
        data["cached"] == true,
        "mixed cold/compiled-cache measurement"
    );
    let outputs = data["outputs"]
        .as_array()
        .context("missing encoder output")?;
    ensure!(outputs.len() == 3, "missing encoder output");
    ensure!(
        data["outputs"] == expected["outputs"],
        "encoder output changed"
    );
    for output in outputs {
        ensure!(valid_sha(&output["sha256"]), "invalid output hash");
        let shape = output["shape"].as_array().context("invalid output shape")?;
        ensure!(
            !shape.is_empty() && shape.iter().all(|v| v.as_u64().is_some_and(|n| n > 0)),
            "invalid output shape"
        );
    }
    for key in ["seconds", "load_seconds"] {
        timing(&data[key])?;
    }
    Ok(())
}

fn validate_rows(report: &Value) -> Result<[&[Value]; 2]> {
    let sides = ROLES.map(|arm| report[arm].as_array().map(Vec::as_slice));
    let [Some(base), Some(candidate)] = sides else {
        anyhow::bail!("seven paired rounds required");
    };
    ensure!(
        base.len() == 7 && candidate.len() == 7,
        "seven paired rounds required"
    );
    let reference = &base[0];
    for row in base.iter().chain(candidate) {
        ensure!(
            row["fixtures"] == reference["fixtures"]
                && row["fixtures"]
                    .as_array()
                    .is_some_and(|items| items.len() == 3 && items.iter().all(valid_sha)),
            "fixture mismatch"
        );
        timing(&row["peak_rss_bytes"])?;
        for mode in MODES {
            validate_outputs(&row["modes"][mode], &reference["modes"][mode])?;
        }
    }
    Ok([base, candidate])
}

fn summary(
    pairs: [&[Value]; 2],
    value: impl Fn(&Value) -> Result<f64>,
    limit: f64,
    label: &str,
) -> Result<Value> {
    let ratios = pairs[0]
        .iter()
        .zip(pairs[1])
        .map(|(a, b)| Ok(value(b)? / value(a)?))
        .collect::<Result<Vec<_>>>()?;
    let middle = median(&ratios)?;
    ensure!(
        middle <= limit,
        "{label}: median regression exceeds {:.0}%: {middle}",
        (limit - 1.0) * 100.0
    );
    Ok(json!({"paired_ratios":ratios,"median_ratio":middle}))
}

pub fn validate(report: &Value) -> Result<Value> {
    let pairs = validate_rows(report)?;
    let mut result = json!({});
    for mode in MODES {
        for key in ["seconds", "load_seconds"] {
            let name = format!("{mode}/{key}");
            result[&name] = summary(pairs, |row| timing(&row["modes"][mode][key]), 1.05, &name)?;
        }
    }
    result["peak_rss"] = summary(
        pairs,
        |row| timing(&row["peak_rss_bytes"]),
        1.10,
        "peak RSS",
    )?;
    Ok(result)
}
