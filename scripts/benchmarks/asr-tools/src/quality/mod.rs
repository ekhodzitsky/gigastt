//! Fail-closed semantic, timing, memory and transcript validation of the seven complete pairs.

mod reviews;
mod sample;

use crate::{
    CASES, Config, ROUNDS, SIDES,
    affinity::{affinity_label, report_cpus},
    assets::pinned_audio_hashes,
    exactly_keys, field, hex_sha, integer, measured_heads, string,
};
use anyhow::{Context, Result, ensure};
pub use sample::positive;
use serde_json::{Map, Value, json};

const LIMITS: [(&str, f64); 4] = [
    ("load_seconds", 1.20),
    ("first_seconds", 1.20),
    ("rss_kib", 1.10),
    ("peak_rss_kib", 1.10),
];
const WARM_LIMIT: f64 = 1.10;

struct Header {
    protocol: u64,
    heads: &'static [&'static str],
    cpus: Vec<u64>,
    affinity: String,
}

fn validate_header(config: &Config, report: &Value, selected: Option<&str>) -> Result<Header> {
    let cpus = report_cpus(field(report, "cpu_affinity")?)?;
    let affinity = affinity_label(&cpus)?;
    ensure!(
        report["inputs_verified"] == true,
        "input verification did not complete"
    );
    ensure!(
        report["audio_sha256"] == pinned_audio_hashes(config)?,
        "audio fingerprints missing or changed"
    );
    ensure!(
        hex_sha(string(report, "harness_sha256")?, 64),
        "missing probe fingerprint"
    );
    let protocol = integer(field(report, "protocol")?)?;
    let heads = measured_heads(selected)?;
    let scope_matches = match selected {
        Some(head) => protocol == 2 && report["selected_head"] == head,
        None => report.get("selected_head").is_none(),
    };
    ensure!(
        matches!(protocol, 1 | 2)
            && scope_matches
            && report["assets"] == config.assets
            && exactly_keys(&report["heads"], heads),
        "incompatible ASR protocol/assets/heads"
    );
    Ok(Header {
        protocol,
        heads,
        cpus,
        affinity,
    })
}

fn validate_revisions(report: &Value) -> Result<()> {
    for side in SIDES {
        ensure!(
            hex_sha(string(field(report, "revisions")?, side)?, 40),
            "missing immutable revision"
        );
        ensure!(
            hex_sha(string(field(report, "binary_sha256")?, side)?, 64),
            "missing binary fingerprint"
        );
    }
    Ok(())
}

fn repetitions(samples: &[Value], head: &str) -> Result<()> {
    for sample in samples {
        ensure!(
            field(sample, "first_text")? == field(&samples[0], "first_text")?,
            "first-call repetition changed"
        );
        for name in CASES {
            let case = field(field(sample, "cases")?, name)?;
            let first = field(field(&samples[0], "cases")?, name)?;
            ensure!(
                field(case, "text")? == field(first, "text")?,
                "ASR repetition changed: {head}/{name}"
            );
        }
    }
    Ok(())
}

fn ratio(base: &[Value], candidate: &[Value], metric: &str, case: Option<&str>) -> Result<f64> {
    let mut ratios = Vec::new();
    for (before, after) in base.iter().zip(candidate) {
        let read = |sample: &Value| -> Result<f64> {
            let value = if let Some(name) = case {
                field(field(sample, "cases")?, name)?
            } else {
                sample
            };
            positive(field(value, metric)?)
        };
        ratios.push(read(after)? / read(before)?);
    }
    ratios.sort_by(f64::total_cmp);
    Ok(ratios[ROUNDS / 2])
}

fn add_ratios(
    ratios: &mut Map<String, Value>,
    head: &str,
    base: &[Value],
    candidate: &[Value],
) -> Result<()> {
    for (metric, limit) in LIMITS {
        let ratio = ratio(base, candidate, metric, None)?;
        ensure!(
            ratio <= limit,
            "ASR regression {head}/{metric}: {ratio:.3}x > {limit:.2}x"
        );
        ratios.insert(format!("{head}/{metric}"), json!(ratio));
    }
    for name in CASES {
        let value = ratio(base, candidate, "seconds", Some(name))?;
        ensure!(
            value <= WARM_LIMIT,
            "ASR regression {head}/{name}: {value:.3}x > {WARM_LIMIT:.2}x"
        );
        ratios.insert(format!("{head}/{name}"), json!(value));
    }
    Ok(())
}

pub(super) struct Comparison<'a> {
    config: &'a Config,
    header: &'a Header,
    report: &'a Value,
    reviews: &'a [Value],
}

impl Comparison<'_> {
    fn check_head(
        &self,
        head: &str,
        applied: &mut Vec<Value>,
        ratios: &mut Map<String, Value>,
    ) -> Result<()> {
        let values = field(&self.report["heads"], head)?;
        let base = field(values, "base")?
            .as_array()
            .context("invalid base samples")?;
        let candidate = field(values, "candidate")?
            .as_array()
            .context("invalid candidate samples")?;
        ensure!(
            base.len() == ROUNDS && candidate.len() == ROUNDS,
            "require seven complete pairs for each head"
        );
        repetitions(base, head)?;
        repetitions(candidate, head)?;
        self.check_transcripts(head, (&base[0], &candidate[0]), applied)?;
        let checks = sample::SampleChecks {
            config: self.config,
            header: self.header,
            reference: &base[0],
            head,
        };
        for sample in base.iter().chain(candidate) {
            checks.check(sample)?;
        }
        add_ratios(ratios, head, base, candidate)
    }

    fn check_transcripts(
        &self,
        head: &str,
        samples: (&Value, &Value),
        applied: &mut Vec<Value>,
    ) -> Result<()> {
        let (base, candidate) = samples;
        for name in CASES {
            let before = field(field(field(base, "cases")?, name)?, "text")?;
            let after = field(field(field(candidate, "cases")?, name)?, "text")?;
            if before == after {
                continue;
            }
            let matched = self
                .reviews
                .iter()
                .filter(|review| {
                    review["base_revision"] == self.report["revisions"]["base"]
                        && review["head"] == head
                        && review["case"] == name
                        && review["base_text"] == *before
                        && review["candidate_text"] == *after
                })
                .collect::<Vec<_>>();
            ensure!(matched.len() == 1, "ASR transcript changed: {head}/{name}");
            applied.push(matched[0].clone());
        }
        Ok(())
    }

    fn validate(&self, applied: &mut Vec<Value>) -> Result<Value> {
        validate_revisions(self.report)?;
        let mut ratios = Map::new();
        for &head in self.header.heads {
            self.check_head(head, applied, &mut ratios)?;
        }
        Ok(Value::Object(ratios))
    }
}

/// Return measured ratios; update applied review evidence even on a later failed gate.
pub fn check(config: &Config, report: &mut Value) -> Result<Value> {
    check_selected(config, report, None)
}

/// Require a matching explicit selection for partial reports. Full reports remain the default.
pub fn check_selected(config: &Config, report: &mut Value, head: Option<&str>) -> Result<Value> {
    let header = validate_header(config, report, head)?;
    let reviews = reviews::reviewed_texts(config, report, header.protocol)?;
    let mut applied = Vec::new();
    let comparison = Comparison {
        config,
        header: &header,
        report,
        reviews: &reviews,
    };
    let result = comparison.validate(&mut applied);
    if header.protocol == 2 {
        report["applied_text_reviews"] = json!(applied);
    }
    result
}
