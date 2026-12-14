//! Production paired gate requires ordinary comparisons and tokenizer controls.
use crate::{criterion, lower_hex, provenance, repository_root, walk};
use anyhow::{Result, ensure};
use std::{
    ffi::OsStr,
    path::{Path, PathBuf},
};

pub const NON_TOKENIZER_CASES: [&str; 12] = [
    "decode_audio/g711_alaw_wav_8k",
    "decode_audio/g711_mulaw_wav_8k",
    "decode_audio/g722_wav_3s",
    "decode_audio/pcm16_wav_3s",
    "decode_telephony_raw/raw_g722_3s",
    "decode_telephony_raw/raw_pcmu_8k",
    "mel_spectrogram/1s_16khz",
    "mel_spectrogram/1s_16khz_reused",
    "mel_spectrogram/5s_16khz",
    "mel_spectrogram/5s_16khz_reused",
    "resample/48k_to_16k_1s",
    "resample/8k_to_16k_1s",
];

/// Each shard checks both revisions locally before the workflow aggregates results.
#[derive(Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Shard {
    Decode,
    Mel,
    Resample,
    Transcript,
    Tokenizer,
}

impl Shard {
    fn targets(self) -> &'static [&'static str] {
        match self {
            Self::Decode => &["decode"],
            Self::Mel => &["mel", "file_scheduling"],
            Self::Resample => &["resample", "raw_telephony"],
            Self::Transcript => &["ctc_beam", "transcript_snapshot"],
            Self::Tokenizer => &[],
        }
    }

    fn cases(self) -> impl Iterator<Item = &'static str> {
        NON_TOKENIZER_CASES
            .into_iter()
            .filter(move |name| match self {
                Self::Decode => name.starts_with("decode_"),
                Self::Mel => name.starts_with("mel_spectrogram/"),
                Self::Resample => name.starts_with("resample/"),
                Self::Transcript | Self::Tokenizer => false,
            })
    }
}

pub struct Comparison<'a> {
    pub root: &'a Path,
    pub paired: &'a Path,
    pub revisions: [&'a str; 2],
    pub retained_only: bool,
}

struct Resolved {
    root: PathBuf,
    paired: PathBuf,
}

fn separate_measurements(comparison: &Comparison<'_>) -> Result<Resolved> {
    let [base, candidate] = comparison.revisions;
    ensure!(
        lower_hex(base, 40) && lower_hex(candidate, 40) && base != candidate,
        "expected distinct full comparison revisions"
    );
    let root = comparison.root.canonicalize()?;
    let paired = comparison.paired.canonicalize()?;
    ensure!(
        !root.starts_with(&paired) && !paired.starts_with(&root),
        "paired and ordinary measurement directories must be separate"
    );
    Ok(Resolved { root, paired })
}

fn check_ordinary(root: &Path, shard: Option<Shard>) -> Result<usize> {
    ensure!(
        !root.join("order-check").exists(),
        "legacy tokenizer measurements mixed into paired gate"
    );
    walk(root, &mut |path| {
        ensure!(
            path.file_name() != Some(OsStr::new("tokenizer_decode")),
            "legacy tokenizer measurements mixed into paired gate"
        );
        Ok(())
    })?;
    let benchmarks = criterion::criterion_benchmarks(root)?;
    let required = match shard {
        Some(shard) => shard.cases().collect::<Vec<_>>(),
        None => NON_TOKENIZER_CASES.to_vec(),
    };
    let missing: Vec<_> = required
        .iter()
        .filter(|name| !benchmarks.contains(&root.join(name)))
        .collect();
    ensure!(
        missing.is_empty(),
        "missing required non-tokenizer measurements: {missing:?}"
    );
    ensure!(
        shard.is_none() || benchmarks.len() == required.len(),
        "unexpected benchmark measurements from another shard"
    );
    criterion::check_criterion(root)
}

fn validate_paired_tokenizer(path: &Path, revisions: [&str; 2]) -> Result<()> {
    let root = repository_root().canonicalize()?;
    let repository = gigastt_tokenizer_tools::identity::Repository::new(&root);
    gigastt_tokenizer_tools::receipts::validate(&repository, path, revisions[0], revisions[1])?;
    Ok(())
}

/// Production gate: no historical fallback, and the original qualified
/// tokenizer validator must succeed after every ordinary receipt check.
pub fn check_paired_criterion(comparison: &Comparison<'_>) -> Result<usize> {
    check_with(
        comparison,
        provenance::validate_benchmark_provenance,
        validate_paired_tokenizer,
    )
}

fn check_with(
    comparison: &Comparison<'_>,
    ordinary_provenance: impl Fn(&Path, [&str; 2], bool) -> Result<()>,
    tokenizer: impl Fn(&Path, [&str; 2]) -> Result<()>,
) -> Result<usize> {
    let resolved = separate_measurements(comparison)?;
    let count = check_ordinary(&resolved.root, None)?;
    ordinary_provenance(
        &resolved.root,
        comparison.revisions,
        comparison.retained_only,
    )?;
    tokenizer(&resolved.paired, comparison.revisions)?;
    Ok(count + 2)
}

/// Validate exactly one CI partition, including the original local artifact checks.
pub fn check_shard(comparison: &Comparison<'_>, shard: Shard) -> Result<usize> {
    check_shard_with(
        comparison,
        shard,
        provenance::benchmark_source_tree,
        validate_paired_tokenizer,
    )
}

fn check_shard_with(
    comparison: &Comparison<'_>,
    shard: Shard,
    tree_of: impl Fn(&str) -> Result<String>,
    tokenizer: impl Fn(&Path, [&str; 2]) -> Result<()>,
) -> Result<usize> {
    ensure!(
        comparison.retained_only,
        "shards do not support legacy shadow runs"
    );
    let resolved = separate_measurements(comparison)?;
    let unused = if shard == Shard::Tokenizer {
        &resolved.root
    } else {
        &resolved.paired
    };
    ensure!(unused.read_dir()?.next().is_none(), "mixed shard reports");
    if shard == Shard::Tokenizer {
        tokenizer(&resolved.paired, comparison.revisions)?;
        return Ok(2);
    }
    let count = match shard {
        Shard::Transcript => check_transcript_runs(&resolved.root)?,
        _ => check_ordinary(&resolved.root, Some(shard))?,
    };
    provenance::validate_inventory(
        &resolved.root,
        comparison.revisions,
        provenance::Inventory::Shard(shard.targets()),
        tree_of,
    )?;
    Ok(count)
}

// These two standalone probes do not produce Criterion estimates.
fn check_transcript_runs(root: &Path) -> Result<usize> {
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Runs {
        base: Vec<String>,
        candidate: Vec<String>,
    }

    let expected = [
        "base-build.jsonl",
        "build-provenance.json",
        "candidate-build.jsonl",
        "transcript-runs.json",
    ];
    let mut files = Vec::new();
    for entry in root.read_dir()? {
        let entry = entry?;
        ensure!(entry.file_type()?.is_file(), "mixed transcript reports");
        files.push(entry.file_name());
    }
    files.sort();
    ensure!(
        files == expected,
        "missing or unexpected transcript evidence"
    );
    let runs: Runs = serde_json::from_slice(&std::fs::read(root.join("transcript-runs.json"))?)?;
    let targets = Shard::Transcript.targets();
    ensure!(
        runs.base == targets && runs.candidate == targets,
        "incomplete transcript runs"
    );
    Ok(targets.len())
}

#[cfg(test)]
mod tests;
