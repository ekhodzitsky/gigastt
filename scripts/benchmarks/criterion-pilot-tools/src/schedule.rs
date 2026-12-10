//! Fixed alternating A/A and A/B pilot schedule with incremental diagnostic reports.

use crate::{
    Artifact, Binaries, CASES, LIMIT, PAIR_COUNT, assess, diagnostics::number, measure, mkdir_new,
    platform, read_json, resolve_path, validated_binaries, write_json,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    io::{self, Write},
    path::Path,
    time::Instant,
};

struct Pilot<'a> {
    output: &'a Path,
    cwd: &'a Path,
    binaries: &'a Binaries,
    report: Value,
    started: Instant,
}

struct Case<'a> {
    target: &'a str,
    name: &'a str,
}

type Pair = (f64, f64);

impl Pilot<'_> {
    fn save(&mut self) -> Result<()> {
        self.report["elapsed_seconds"] = json!(self.started.elapsed().as_secs_f64());
        write_json(&self.output.join("report.json"), &self.report)
    }

    fn block(&mut self, case: &Case<'_>, index: usize, mode: &str) -> Result<usize> {
        let order = if index.is_multiple_of(2) {
            ["a", "b"]
        } else {
            ["b", "a"]
        };
        let measurements = self.report["cases"][case.name]["measurements"]
            .as_array_mut()
            .context("invalid case report")?;
        measurements.push(json!({"index":index,"mode":mode,"order":order,"arms":{}}));
        Ok(measurements.len() - 1)
    }

    fn measure_block(
        &mut self,
        case: &Case<'_>,
        index_mode: (usize, &str),
        measure: &mut impl FnMut(&Artifact, &str, &Path, &Path) -> Result<Value>,
    ) -> Result<Pair> {
        let (index, mode) = index_mode;
        let block = self.block(case, index, mode)?;
        let order = if index.is_multiple_of(2) {
            ["a", "b"]
        } else {
            ["b", "a"]
        };
        for arm in order {
            let side = if mode == "aa" || arm == "a" {
                "base"
            } else {
                "candidate"
            };
            let binary = self
                .binaries
                .get(&(side.to_owned(), case.target.to_owned()))
                .context("missing benchmark executable")?;
            let home = self
                .output
                .join(case.name)
                .join(format!("{index}-{mode}"))
                .join(arm);
            let row = measure(binary, case.name, &home, self.cwd)?;
            self.report["cases"][case.name]["measurements"][block]["arms"][arm] = row;
            self.save()?;
        }
        let arms = &self.report["cases"][case.name]["measurements"][block]["arms"];
        Ok((
            number(&arms["a"]["mean_ns"])?,
            number(&arms["b"]["mean_ns"])?,
        ))
    }

    fn measure_case(
        &mut self,
        case: &Case<'_>,
        measure: &mut impl FnMut(&Artifact, &str, &Path, &Path) -> Result<Value>,
    ) -> Result<()> {
        self.report["cases"][case.name] = json!({"measurements":[]});
        let mut aa = Vec::new();
        let mut ab = Vec::new();
        for index in 0..PAIR_COUNT {
            // Alternate mode and arm order without adaptive retries.
            let modes = if index.is_multiple_of(2) {
                ["aa", "ab"]
            } else {
                ["ab", "aa"]
            };
            for mode in modes {
                let pair = self.measure_block(case, (index, mode), measure)?;
                if mode == "aa" {
                    aa.push(pair);
                } else {
                    ab.push(pair);
                }
            }
        }
        self.finish_case(case, &aa, &ab)
    }
    fn finish_case(&mut self, case: &Case<'_>, aa: &[Pair], ab: &[Pair]) -> Result<()> {
        let assessment = assess(aa, ab)?;
        for (key, value) in assessment
            .as_object()
            .context("invalid criterion assessment")?
        {
            self.report["cases"][case.name][key] = value.clone();
        }
        println!(
            "{} {}",
            case.name,
            self.report["cases"][case.name]["outcome"]
                .as_str()
                .context("missing outcome")?
        );
        io::stdout().flush()?;
        self.save()
    }
}

/// Validate before allocating separate pilot output; every measurement remains diagnostic.
pub fn run_with(
    provenance_path: &Path,
    out: &Path,
    cwd: &Path,
    mut measure: impl FnMut(&Artifact, &str, &Path, &Path) -> Result<Value>,
) -> Result<()> {
    let provenance_path = resolve_path(provenance_path)?;
    let out = resolve_path(out)?;
    ensure!(
        !out.starts_with(
            provenance_path
                .parent()
                .context("missing provenance parent")?
        ),
        "pilot output must be separate from normal Criterion reports"
    );
    let provenance = read_json(&provenance_path)?;
    let binaries = validated_binaries(&provenance)?;
    mkdir_new(&out)?;
    write_json(&out.join("build-provenance.json"), &provenance)?;
    let mut pilot = Pilot {
        output: &out,
        cwd,
        binaries: &binaries,
        started: Instant::now(),
        report: json!({"platform":platform::platform(),"pairs_per_mode":PAIR_COUNT,"limit":LIMIT,"cases":{},"complete":false}),
    };
    pilot.save()?;
    for (target, cases) in CASES {
        for name in cases {
            pilot.measure_case(&Case { target, name }, &mut measure)?;
        }
    }
    validated_binaries(&provenance)?;
    pilot.report["complete"] = json!(true);
    pilot.save()
}

pub fn run(provenance: &Path, out: &Path, cwd: &Path) -> Result<()> {
    run_with(provenance, out, cwd, measure)
}
