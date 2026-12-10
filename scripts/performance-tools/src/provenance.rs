//! Bind benchmark measurements to the exact independent artifact inventories.
use crate::{read_json, repository_root};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs::File,
    io::Read,
    path::{Path, PathBuf},
    process::Command,
};

pub const BENCHMARK_TARGETS: [&str; 8] = [
    "ctc_beam",
    "decode",
    "file_scheduling",
    "mel",
    "raw_telephony",
    "resample",
    "tokenizer",
    "transcript_snapshot",
];

/// Resolve the exact Git tree from the repository containing the tool.
pub fn benchmark_source_tree(revision: &str) -> Result<String> {
    ensure!(crate::lower_hex(revision, 40), "expected exact revision");
    let result = Command::new("git")
        .current_dir(repository_root())
        .args(["rev-parse", "--verify", &format!("{revision}^{{tree}}")])
        .output()?;
    ensure!(
        result.status.success(),
        "cannot resolve benchmark source tree"
    );
    Ok(String::from_utf8(result.stdout)?.trim().to_owned())
}

struct Identity {
    target: PathBuf,
    names: BTreeSet<String>,
}

struct Source<'a> {
    side: &'a str,
    revision: &'a str,
    tree: &'a str,
}

fn validate_identity(
    root: &Path,
    source: &Source<'_>,
    record: &Value,
    retained_only: bool,
) -> Result<Identity> {
    let side = source.side;
    ensure!(
        record["source_revision"] == source.revision
            && record["source_tree"] == source.tree
            && record["tracked_diff_sha256"] == digest_bytes(b""),
        "invalid {side} benchmark source identity"
    );
    let target = Path::new(
        record["target_dir"]
            .as_str()
            .context("missing target dir")?,
    )
    .canonicalize()?;
    let expected = root
        .parent()
        .context("missing report parent")?
        .join("benchmark-builds")
        .join(side)
        .join(source.revision)
        .canonicalize()?;
    ensure!(
        target == expected,
        "{side} benchmark target does not match its revision"
    );
    let names = validate_artifacts(&target, side, record, retained_only)?;
    validate_names(&names, side, retained_only)?;
    Ok(Identity { target, names })
}

fn validate_names(names: &BTreeSet<String>, side: &str, retained_only: bool) -> Result<()> {
    let required = BENCHMARK_TARGETS
        .into_iter()
        .filter(|name| !retained_only || *name != "tokenizer")
        .map(str::to_owned)
        .collect::<BTreeSet<_>>();
    ensure!(
        required.is_subset(names),
        "missing {side} benchmark targets: {:?}",
        required.difference(names).collect::<Vec<_>>()
    );
    ensure!(
        !retained_only || names == &required,
        "unexpected {side} benchmark targets: {:?}",
        names.difference(&required).collect::<Vec<_>>()
    );
    Ok(())
}

fn validate_artifacts(
    target: &Path,
    side: &str,
    record: &Value,
    retained_only: bool,
) -> Result<BTreeSet<String>> {
    let mut names = BTreeSet::new();
    let mut paths = BTreeSet::new();
    let artifacts = record["executables"]
        .as_array()
        .context("missing benchmark artifacts")?;
    for artifact in artifacts {
        let kind = artifact.get("kind").context("missing benchmark kind")?;
        if kind != &serde_json::json!(["bench"]) {
            ensure!(!retained_only, "unexpected {side} non-benchmark executable");
            continue;
        }
        let name = artifact["target"]
            .as_str()
            .context("invalid benchmark target")?;
        ensure!(
            names.insert(name.to_owned()),
            "duplicate {side} benchmark target"
        );
        let path = artifact_path(artifact)?;
        ensure!(
            path.starts_with(target),
            "{side} benchmark outside its target"
        );
        ensure!(
            paths.insert(path.clone()) || !retained_only,
            "ambiguous {side} benchmark executable path"
        );
        validate_file(&path, side, artifact)?;
    }
    Ok(names)
}

fn artifact_path(artifact: &Value) -> Result<PathBuf> {
    Ok(Path::new(
        artifact["path"]
            .as_str()
            .context("missing benchmark path")?,
    )
    .canonicalize()?)
}

fn validate_file(path: &Path, side: &str, artifact: &Value) -> Result<()> {
    let hash = digest_file(path)?;
    ensure!(
        artifact["sha256"] == hash,
        "{side} benchmark executable changed"
    );
    Ok(())
}

fn encode_digest(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

pub(crate) fn digest_bytes(bytes: &[u8]) -> String {
    encode_digest(&Sha256::digest(bytes))
}

fn digest_file(path: &Path) -> Result<String> {
    let mut input = File::open(path)?;
    let mut sha = Sha256::new();
    let mut buffer = [0; 64 * 1024];
    loop {
        let size = input.read(&mut buffer)?;
        if size == 0 {
            break;
        }
        sha.update(&buffer[..size]);
    }
    Ok(encode_digest(&sha.finalize()))
}

/// Provenance must bind both ordinary measurement sides to current artifact bytes.
pub fn validate_benchmark_provenance(
    root: &Path,
    revisions: [&str; 2],
    retained_only: bool,
) -> Result<()> {
    validate_provenance(root, revisions, retained_only, benchmark_source_tree)
        .context("invalid or missing benchmark provenance")
}

pub(crate) fn validate_provenance(
    root: &Path,
    revisions: [&str; 2],
    retained_only: bool,
    tree_of: impl Fn(&str) -> Result<String>,
) -> Result<()> {
    let records = read_json(&root.join("build-provenance.json"))?;
    let object = records
        .as_object()
        .context("invalid comparison provenance sides")?;
    ensure!(
        object.len() == 2 && object.contains_key("base") && object.contains_key("candidate"),
        "invalid comparison provenance sides"
    );
    let mut identities = Vec::new();
    for (side, revision) in ["base", "candidate"].into_iter().zip(revisions) {
        let tree = tree_of(revision)?;
        let source = Source {
            side,
            revision,
            tree: &tree,
        };
        identities.push(validate_identity(
            root,
            &source,
            &records[side],
            retained_only,
        )?);
    }
    let base = &identities[0];
    let candidate = &identities[1];
    ensure!(
        !base.target.starts_with(&candidate.target)
            && !candidate.target.starts_with(&base.target)
            && base.names == candidate.names,
        "benchmark target sets must be independent and comparable"
    );
    Ok(())
}
