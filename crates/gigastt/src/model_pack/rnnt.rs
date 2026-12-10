//! Trusted single-archive RNNT plan, canonical build, and verified installation.

use crate::model_pack::{
    archive::{Member, Members, Sources, unpack_archive, valid_basename, write_archive},
    catalogue::{exact_fields, number, object, read_small, text},
    digest::{MAX_ARCHIVE_BYTES, Payload, archive_digest, expected_digest},
    download::{download_bounded, require_https},
    filesystem::{
        PreparedDestination, Verification, ensure_absent, ensure_verifier, parent, regular_reader,
        verify_signature, write_new,
    },
};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{
    fs::{self, OpenOptions},
    io::Seek,
    path::{Path, PathBuf},
};

pub const CATALOGUE_NAME: &str = "gigaam-v4-rnnt-fp32-cpu-v1.json";

pub struct RnntPlan {
    pub archive: String,
    pub members: Members,
}

pub fn qualified_plan(catalogue_path: &Path) -> Result<RnntPlan> {
    let raw = read_small(catalogue_path, 64 * 1024)?;
    let catalogue: Value = serde_json::from_slice(&raw)?;
    let name = text(&catalogue, "archive")?.to_owned();
    ensure!(valid_basename(&name), "Invalid pinned archive basename");
    let license = pinned_license(catalogue_path, &catalogue["license"])?;
    let mut members = Members::new();
    insert(&mut members, "LICENSE-GigaAM".into(), license)?;
    insert(&mut members, "PROVENANCE.json".into(), Payload::bytes(raw))?;
    for (profile, config) in object(&catalogue["profiles"])? {
        ensure!(
            matches!(profile.as_str(), "file" | "native"),
            "Invalid pinned profile"
        );
        insert_profile(&mut members, profile, config, &catalogue["provenance"])?;
    }
    let checksums = members
        .iter()
        .map(|(name, member)| format!("{}  {name}\n", member.payload.sha256))
        .collect::<String>();
    insert(
        &mut members,
        "SHA256SUMS".into(),
        Payload::bytes(checksums.into_bytes()),
    )?;
    Ok(RnntPlan {
        archive: name,
        members,
    })
}

fn pinned_license(catalogue_path: &Path, notice: &Value) -> Result<Payload> {
    ensure!(
        text(notice, "notice")? == "licences/GigaAM-MIT.txt",
        "Invalid pinned license path"
    );
    let license = read_small(
        &parent(catalogue_path).join("licences/GigaAM-MIT.txt"),
        64 * 1024,
    )?;
    let license = Payload::bytes(license);
    ensure!(
        license.size == number(notice, "bytes")? && license.sha256 == text(notice, "sha256")?,
        "Pinned GigaAM MIT notice mismatch"
    );
    Ok(license)
}

fn insert(members: &mut Members, name: String, payload: Payload) -> Result<()> {
    ensure!(
        !members.contains_key(&name),
        "Invalid or duplicate pinned model basename"
    );
    members.insert(
        name.clone(),
        Member {
            destination: name,
            payload,
        },
    );
    Ok(())
}

fn insert_profile(
    members: &mut Members,
    profile: &str,
    config: &Value,
    provenance: &Value,
) -> Result<()> {
    insert(
        members,
        format!("{profile}/manifest.toml"),
        Payload::bytes(manifest(config, provenance)?),
    )?;
    for artifact in object(&config["artifacts"])?.values() {
        let basename = text(artifact, "file")?;
        ensure!(
            valid_basename(basename),
            "Invalid or duplicate pinned model basename"
        );
        let payload = Payload::pinned(number(artifact, "bytes")?, text(artifact, "sha256")?)?;
        insert(members, format!("{profile}/{basename}"), payload)?;
    }
    Ok(())
}

fn manifest(profile: &Value, provenance: &Value) -> Result<Vec<u8>> {
    let mut fields = vec![
        "schema_version",
        "family",
        "head",
        "styles",
        "mode",
        "precision",
        "provider",
        "abi",
    ];
    if text(profile, "mode")? == "streaming" {
        fields.extend(["future_context_ms", "left_context_frames", "state_schema"]);
    }
    fields.push("external_data");
    let mut lines = Vec::new();
    assignments(&mut lines, profile, fields)?;
    lines.extend([String::new(), "[provenance]".into()]);
    const PROVENANCE: [&str; 6] = [
        "source_repository",
        "source_revision",
        "model_repository",
        "model_revision",
        "checkpoint_sha256",
        "license",
    ];
    exact_fields(provenance, &PROVENANCE)?;
    assignments(&mut lines, provenance, PROVENANCE)?;
    append_artifacts(&mut lines, profile)?;
    Ok((lines.join("\n") + "\n").into_bytes())
}

fn append_artifacts(lines: &mut Vec<String>, profile: &Value) -> Result<()> {
    const FILE: [&str; 7] = [
        "encoder",
        "raw_decoder",
        "raw_joint",
        "raw_tokenizer",
        "e2e_decoder",
        "e2e_joint",
        "e2e_tokenizer",
    ];
    const NATIVE: [&str; 11] = [
        "frontend",
        "step",
        "e2e_decoder",
        "e2e_joint",
        "raw_decoder",
        "raw_joint",
        "e2e_tokenizer",
        "raw_tokenizer",
        "official_state_manifest",
        "official_manifest_alias",
        "official_saved_config",
    ];
    let roles = if text(profile, "mode")? == "streaming" {
        NATIVE.as_slice()
    } else {
        FILE.as_slice()
    };
    let artifacts = &profile["artifacts"];
    exact_fields(artifacts, roles)?;
    for role in roles {
        lines.extend([String::new(), format!("[artifacts.{role}]")]);
        assignments(lines, &artifacts[*role], ["file", "bytes", "sha256"])?;
    }
    Ok(())
}

fn assignments<'a>(
    lines: &mut Vec<String>,
    value: &Value,
    fields: impl IntoIterator<Item = &'a str>,
) -> Result<()> {
    for field in fields {
        let item = value
            .get(field)
            .with_context(|| format!("Missing manifest field {field}"))?;
        lines.push(format!("{field} = {}", json_value(item)?));
    }
    Ok(())
}

fn json_value(value: &Value) -> Result<String> {
    if let Some(items) = value.as_array() {
        let items: Result<Vec<_>, _> = items.iter().map(serde_json::to_string).collect();
        return Ok(format!("[{}]", items?.join(", ")));
    }
    Ok(serde_json::to_string(value)?)
}

pub fn build_bundle(
    plan: &RnntPlan,
    file_dir: &Path,
    stream_dir: &Path,
    output_dir: &Path,
) -> Result<PathBuf> {
    let mut sources = Sources::new();
    for (name, member) in &plan.members {
        if member.payload.data.is_some() {
            continue;
        }
        let (profile, name) = name.split_once('/').context("Invalid pinned model path")?;
        let directory = if profile == "file" {
            file_dir
        } else {
            stream_dir
        };
        sources.insert(member.destination.clone(), directory.join(name));
    }
    let destination = PreparedDestination::new(output_dir)?;
    let archive = destination.staging().join(&plan.archive);
    let mut output = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&archive)?;
    let (_, sha256) = write_archive(&mut output, &plan.members, &sources)?;
    output.sync_all()?;
    write_new(
        &destination.staging().join("SHA256SUMS.txt"),
        format!("{sha256}  {}\n", plan.archive).as_bytes(),
    )?;
    destination.publish()?;
    Ok(output_dir.join(&plan.archive))
}

pub fn install_archive(
    archive: &Path,
    destination: &Path,
    members: &Members,
    pin: &Verification<'_>,
) -> Result<PathBuf> {
    ensure_verifier(pin.signature)?;
    let destination = PreparedDestination::new(destination)?;
    let mut source = regular_reader(archive)?;
    ensure!(
        source.metadata()?.len() <= MAX_ARCHIVE_BYTES,
        "Archive exceeds compressed size limit"
    );
    let expected = expected_digest(pin.sha256)?;
    ensure!(
        archive_digest(&mut source)? == expected,
        "Archive SHA-256 mismatch"
    );
    if let Some(signature) = pin.signature {
        verify_signature(&source, signature)?;
        source.rewind()?;
    }
    ensure!(
        unpack_archive(&mut source, destination.staging(), members)? == expected,
        "Archive SHA-256 changed during extraction"
    );
    destination.publish()
}

pub fn download_bundle(
    plan: &RnntPlan,
    url: &str,
    destination: &Path,
    pin: &Verification<'_>,
) -> Result<PathBuf> {
    ensure_verifier(pin.signature)?;
    ensure_absent(destination)?;
    let url = require_https(url)?;
    fs::create_dir_all(parent(destination))?;
    let workspace = tempfile::Builder::new()
        .prefix(".gigastt-v4-download-")
        .tempdir_in(parent(destination))?;
    let archive = workspace.path().join(&plan.archive);
    download_bounded(&url, &archive, MAX_ARCHIVE_BYTES)?;
    install_archive(&archive, destination, &plan.members, pin)
}
