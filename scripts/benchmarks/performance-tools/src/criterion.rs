//! Criterion comparison with the original 5% lower confidence bound limit.
use crate::{number, read_json, walk};
use anyhow::{Context, Result, ensure};
use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
};

pub const CRITERION_REGRESSION_LIMIT: f64 = 0.05;

/// Verify baseline/current point estimates and their finite change interval.
pub fn criterion_interval(benchmark: &Path) -> Result<(f64, f64)> {
    interval(benchmark).with_context(|| {
        format!(
            "invalid or missing benchmark data for {}",
            benchmark.display()
        )
    })
}

fn interval(benchmark: &Path) -> Result<(f64, f64)> {
    for version in ["main", "new"] {
        let estimate = read_json(&benchmark.join(version).join("estimates.json"))?;
        number(&estimate["mean"]["point_estimate"], true)?;
    }
    let change = read_json(&benchmark.join("change/estimates.json"))?;
    let interval = &change["mean"]["confidence_interval"];
    let lower = number(&interval["lower_bound"], false)?;
    let upper = number(&interval["upper_bound"], false)?;
    ensure!(
        lower <= upper && lower > -1.0,
        "invalid confidence interval"
    );
    Ok((lower, upper))
}

/// The ordinary measurement inventories must be present and exactly comparable.
pub fn criterion_benchmarks(root: &Path) -> Result<BTreeSet<PathBuf>> {
    let order_reports = root.join("order-check");
    let mut baseline = BTreeSet::new();
    let mut current = BTreeSet::new();
    if root.is_dir() {
        walk(root, &mut |path| {
            if path.starts_with(&order_reports)
                || path.file_name().and_then(|p| p.to_str()) != Some("estimates.json")
            {
                return Ok(());
            }
            if let Some(parent) = path.parent() {
                let benchmark = parent
                    .parent()
                    .context("missing benchmark directory")?
                    .to_path_buf();
                match parent.file_name().and_then(|p| p.to_str()) {
                    Some("main") => {
                        baseline.insert(benchmark);
                    }
                    Some("new") => {
                        current.insert(benchmark);
                    }
                    _ => {}
                }
            }
            Ok(())
        })?;
    }
    ensure!(
        !baseline.is_empty() && baseline == current,
        "missing benchmark measurements: baseline-only={:?}, current-only={:?}",
        baseline.difference(&current).collect::<Vec<_>>(),
        current.difference(&baseline).collect::<Vec<_>>()
    );
    Ok(baseline)
}

/// Require all measured lower confidence bounds to be at most 5%.
pub fn check_criterion(root: &Path) -> Result<usize> {
    let baseline = criterion_benchmarks(root)?;
    let mut regressions = Vec::new();
    for benchmark in &baseline {
        let (lower, _) = criterion_interval(benchmark)?;
        if lower > CRITERION_REGRESSION_LIMIT {
            let relative = benchmark.strip_prefix(root)?;
            regressions.push(format!(
                "{}: lower confidence bound +{:.1}%",
                relative.display(),
                lower * 100.0
            ));
        }
    }
    ensure!(
        regressions.is_empty(),
        "performance regressions above 5%:\n{}",
        regressions.join("\n")
    );
    Ok(baseline.len())
}

/// Historical tokenizer runs require stable same-binary and reverse-order controls.
pub fn check_tokenizer_order(root: &Path) -> Result<()> {
    let order = root.join("order-check");
    let tokenizer = Path::new("tokenizer_decode/decode_64_ids");
    let (control_lower, control_upper) =
        criterion_interval(&order.join("control").join(tokenizer))?;
    let limit = CRITERION_REGRESSION_LIMIT;
    ensure!(
        control_lower >= -limit && control_upper <= limit,
        "unstable tokenizer measurement: same-binary interval [{:+.2}%, {:+.2}%] exceeds ±{:.0}%",
        control_lower * 100.0,
        control_upper * 100.0,
        limit * 100.0
    );
    let (_, reverse_upper) = criterion_interval(&order.join("reverse").join(tokenizer))?;
    // Invert the reverse ratio's upper bound to the candidate's lower bound.
    ensure!(
        reverse_upper >= 1.0 / (1.0 + limit) - 1.0,
        "tokenizer regression in reverse run: lower confidence bound {:+.2}% exceeds {:.0}%",
        (1.0 / (1.0 + reverse_upper) - 1.0) * 100.0,
        limit * 100.0
    );
    Ok(())
}
