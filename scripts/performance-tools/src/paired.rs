//! Production paired gate requires ordinary comparisons and tokenizer controls.
use crate::{criterion, lower_hex, provenance, repository_root, walk};
use anyhow::{Result, ensure};
use std::{
    ffi::OsStr,
    path::{Path, PathBuf},
    process::Command,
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

fn check_ordinary(root: &Path) -> Result<usize> {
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
    let missing: Vec<_> = NON_TOKENIZER_CASES
        .into_iter()
        .filter(|name| !benchmarks.contains(&root.join(name)))
        .collect();
    ensure!(
        missing.is_empty(),
        "missing required non-tokenizer measurements: {missing:?}"
    );
    criterion::check_criterion(root)
}

fn validate_paired_tokenizer(path: &Path, revisions: [&str; 2]) -> Result<()> {
    // The qualified tokenizer validator owns raw statistical recomputation,
    // native/ELF receipts, and runner identity checks. Keep its complete
    // implementation until that independently qualified tool is migrated.
    let script_dir = repository_root().join("scripts").canonicalize()?;
    let script = "import sys; sys.path.insert(0, sys.argv[1]); from tokenizer_comparison import validate; validate(*sys.argv[2:])";
    let output = Command::new("python3")
        .arg("-I")
        .arg("-c")
        .arg(script)
        .arg(script_dir)
        .arg(path)
        .args(revisions)
        .output()?;
    ensure!(
        output.status.success(),
        "paired tokenizer validation failed: {}",
        String::from_utf8_lossy(&output.stderr).trim()
    );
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
    let count = check_ordinary(&resolved.root)?;
    ordinary_provenance(
        &resolved.root,
        comparison.revisions,
        comparison.retained_only,
    )?;
    tokenizer(&resolved.paired, comparison.revisions)?;
    Ok(count + 2)
}

#[cfg(test)]
mod tests;
