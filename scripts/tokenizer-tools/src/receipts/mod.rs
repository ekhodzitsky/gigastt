//! Exact raw receipt recomputation: source, artifacts, output, session, resources.
use crate::{
    array, exact_object,
    identity::{Repository, compiler_identity},
    json_file, json_lines,
    paired::{self, Row},
    sha, wrapper,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

pub(crate) mod provenance;
pub use provenance::validate_provenance;

pub fn output_pins() -> Value {
    json!({
        "64":{"bytes":145,"sha256":"c72f0aaf4b721daa6f3e028b307a95131c6e5ace623d42f0cdbbfc2da6cc1f6d"},
        "1024":{"bytes":2381,"sha256":"849cf58a8e84993a4600d64c05acc7da1d6ccb4131d7404d2f3f7460eba1c75a"},
        "edge-0":{"bytes":0,"sha256":"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
        "edge-1":{"bytes":0,"sha256":"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
        "edge-2":{"bytes":20,"sha256":"7e244c968aa0ca39fbdd90a47a78df20b3afbf7f75f8f3c6963e3600c33af06a"},
        "edge-3":{"bytes":24,"sha256":"ba31ec520813a5000f9af2c87f52a7c5754ebf14d63a075255f537108aee67ff"},
    })
}

fn output_address(row: &Value, role: &str, path: &Path) -> Result<u64> {
    let fields = [
        "role", "path", "sha256", "address", "device", "inode", "outputs",
    ];
    let expected = crate::identity::file_record(path)?;
    ensure!(
        exact_object(row, &fields)
            && row["role"] == role
            && row["path"] == json!(path)
            && row["sha256"] == expected["sha256"]
            && row["device"] == expected["device"]
            && row["inode"] == expected["inode"]
            && row["outputs"] == output_pins(),
        "tokenizer output or module identity mismatch"
    );
    let address = row["address"].as_u64().context("invalid module address")?;
    ensure!(address > 0, "invalid module address");
    Ok(address)
}

pub fn validate_outputs(output: &Path, paths: &[PathBuf; 3]) -> Result<[u64; 3]> {
    let receipt = json_file(&output.join("output-verification.json"))?;
    ensure!(
        exact_object(&receipt, &["vm_slot", "mode", "before", "after"])
            && receipt["vm_slot"].as_u64() == Some(0)
            && receipt["mode"] == "timed"
            && receipt["before"] == receipt["after"],
        "missing consistent timed tokenizer pre/post output verification"
    );
    let rows = array(&receipt["before"], "tokenizer output roles")?;
    ensure!(rows.len() == 3, "missing tokenizer output roles");
    let mut addresses = [0u64; 3];
    for (index, role) in ["base", "duplicate", "candidate"].into_iter().enumerate() {
        addresses[index] = output_address(&rows[index], role, &paths[index])?;
    }
    ensure!(
        addresses.into_iter().collect::<BTreeSet<_>>().len() == 3,
        "tokenizer module addresses are not distinct"
    );
    Ok(addresses)
}

fn session_header(header: &Value, paths: &[PathBuf; 3], addresses: &[u64; 3]) -> Result<()> {
    let fields = [
        "protocol",
        "blocks_per_cell",
        "vm_slot",
        "cpu",
        "allowed_cpus",
        "library_addresses",
        "base_sha",
        "candidate_sha",
    ];
    ensure!(
        exact_object(header, &fields),
        "wrong tokenizer session header"
    );
    ensure!(
        header["protocol"] == paired::PROTOCOL
            && header["blocks_per_cell"].as_u64() == Some(paired::BLOCKS as u64)
            && header["vm_slot"].as_u64() == Some(0)
            && header["base_sha"] == sha(&paths[0])?
            && header["candidate_sha"] == sha(&paths[2])?
            && header["library_addresses"] == json!(addresses),
        "wrong tokenizer session provenance"
    );
    let allowed = array(&header["allowed_cpus"], "allowed CPU set")?;
    let cpu = header["cpu"].as_u64().context("invalid pinned CPU")?;
    let mut unique = BTreeSet::new();
    for value in allowed {
        let cpu = value.as_u64().context("invalid allowed CPU")?;
        ensure!(unique.insert(cpu), "duplicate allowed CPU");
    }
    ensure!(unique.contains(&cpu), "wrong tokenizer session provenance");
    Ok(())
}

pub fn validate_session(
    output: &Path,
    paths: &[PathBuf; 3],
    addresses: &[u64; 3],
) -> Result<Value> {
    let records = json_lines(&output.join("session.jsonl"))?;
    ensure!(
        records.len() == paired::planned_blocks(0)?.len() + 2,
        "incomplete tokenizer raw session"
    );
    session_header(&records[0], paths, addresses)?;
    let rows = records[1..records.len() - 1]
        .iter()
        .cloned()
        .map(serde_json::from_value::<Row>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let result = paired::assess(0, &rows)?;
    ensure!(
        result == records[records.len() - 1],
        "tokenizer raw interval assessment mismatch"
    );
    ensure!(
        result["control_pass"] == true,
        "tokenizer regression or invalid controls: {}",
        result["invalid_controls"]
    );
    Ok(result)
}

/// Recompute every qualified report check on the same hosted runner.
pub fn validate(
    repository: &Repository<'_>,
    output: &Path,
    base: &str,
    candidate: &str,
) -> Result<Value> {
    repository.exact_revision(base)?;
    repository.exact_revision(candidate)?;
    let output = output.canonicalize()?;
    let runner = repository.runner_identity(candidate)?;
    ensure!(
        json_file(&output.join("runner.json"))? == runner,
        "tokenizer runner/revision receipt mismatch"
    );
    ensure!(
        json_file(&output.join("compiler.json"))? == compiler_identity()?,
        "tokenizer compiler receipt mismatch"
    );
    wrapper(repository.root)?;
    crate::resources::validate_phase_timing(
        &output,
        crate::resources::validate_resources(&output)?,
    )?;
    let paths = validate_provenance(repository, &output, [base, candidate], &runner)?;
    let addresses = validate_outputs(&output, &paths)?;
    let result = validate_session(&output, &paths, &addresses)?;
    ensure!(
        json_file(&output.join("assessment.json"))? == result,
        "stored tokenizer assessment differs from raw recomputation"
    );
    Ok(result)
}
