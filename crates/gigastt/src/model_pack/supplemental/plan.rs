//! Trusted deterministic volume partition and canonical provenance metadata.

use crate::model_pack::{
    archive::{
        METADATA_RESERVE, Member, Members, RAW_VOLUME_CAP, Sources, end_padding, tar_cost,
        valid_basename,
    },
    catalogue::canonical_json,
    digest::{Payload, digest, expected_digest},
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

#[derive(Debug)]
pub struct Plan {
    pub bundle: String,
    pub runtime: BTreeMap<String, Payload>,
    pub volumes: Vec<Volume>,
    pub trusted_plan_sha256: String,
}

#[derive(Debug)]
pub struct Volume {
    pub name: String,
    pub members: Members,
}

pub struct PlanMetadata {
    pub provenance: Vec<u8>,
    pub license: Vec<u8>,
}

pub(crate) fn strict_name(name: &str) -> Result<&str> {
    ensure!(
        valid_basename(name),
        "Invalid trusted payload basename: {name:?}"
    );
    Ok(name)
}

fn strict_destination(name: &str) -> Result<()> {
    let (mode, basename) = name
        .split_once('/')
        .context("Invalid trusted payload destination")?;
    ensure!(
        matches!(mode, "file" | "native" | "sidecar"),
        "Invalid trusted payload destination"
    );
    strict_name(basename)?;
    Ok(())
}

fn safe_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 80
        && id.as_bytes()[0].is_ascii_alphanumeric()
        && id
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

pub fn make_plan(
    bundle: &str,
    runtime: BTreeMap<String, Payload>,
    metadata: PlanMetadata,
    raw_cap: u64,
) -> Result<Plan> {
    ensure!(
        safe_id(bundle)
            && !runtime.is_empty()
            && raw_cap > 0
            && raw_cap <= RAW_VOLUME_CAP - METADATA_RESERVE,
        "Invalid supplemental bundle or raw volume limit"
    );
    validate_runtime(&runtime, raw_cap)?;
    let buckets = partition(&runtime, raw_cap)?;
    let common = common_members(&runtime, metadata);
    let volumes = make_volumes(bundle, buckets, &common)?;
    let rows: Vec<_> = volumes
        .iter()
        .map(|volume| {
            json!({
                "name": volume.name, "members": member_metadata(&volume.members)
            })
        })
        .collect();
    let raw = canonical_json(&json!({"bundle": bundle, "volumes": rows}))?;
    Ok(Plan {
        bundle: bundle.to_owned(),
        runtime,
        volumes,
        trusted_plan_sha256: digest(&raw),
    })
}

fn make_volumes(bundle: &str, buckets: Vec<Members>, common: &Members) -> Result<Vec<Volume>> {
    let parts = buckets.len();
    let mut volumes = Vec::new();
    for (index, members) in buckets.into_iter().enumerate() {
        let part = index + 1;
        volumes.push(make_volume(
            VolumeIdentity {
                bundle,
                part,
                parts,
            },
            members,
            common,
        )?);
    }
    Ok(volumes)
}

fn validate_runtime(runtime: &BTreeMap<String, Payload>, raw_cap: u64) -> Result<()> {
    for (name, payload) in runtime {
        strict_destination(name)?;
        ensure!(
            payload.size > 0 && payload.size <= raw_cap,
            "Invalid pinned runtime payload"
        );
        expected_digest(&payload.sha256)?;
        ensure!(
            payload.data.is_none(),
            "Runtime payload must be read from the exact local export"
        );
    }
    Ok(())
}

fn partition(runtime: &BTreeMap<String, Payload>, raw_cap: u64) -> Result<Vec<Members>> {
    let mut buckets = Vec::new();
    let mut members = Members::new();
    let mut total = 0;
    for (index, (name, payload)) in runtime.iter().enumerate() {
        let cost = tar_cost(payload.size);
        ensure!(
            cost <= raw_cap,
            "A single member exceeds the raw volume limit"
        );
        if total + cost > raw_cap {
            buckets.push(std::mem::take(&mut members));
            total = 0;
        }
        members.insert(
            format!("payload/{index:06}.bin"),
            Member {
                destination: name.clone(),
                payload: payload.clone(),
            },
        );
        total += cost;
    }
    buckets.push(members);
    ensure!(buckets.len() <= 99, "Too many volumes");
    Ok(buckets)
}

fn common_members(runtime: &BTreeMap<String, Payload>, metadata: PlanMetadata) -> Members {
    let mut common = Members::new();
    for (name, bytes) in [
        ("LICENSE-GigaAM", metadata.license),
        ("PROVENANCE.json", metadata.provenance),
    ] {
        common.insert(
            name.to_owned(),
            Member {
                destination: name.to_owned(),
                payload: Payload::bytes(bytes),
            },
        );
    }
    let mut entries = runtime.clone();
    for (name, member) in &common {
        entries.insert(name.clone(), member.payload.clone());
    }
    let sums: String = entries
        .iter()
        .map(|(name, payload)| format!("{}  {name}\n", payload.sha256))
        .collect();
    common.insert(
        "SHA256SUMS".into(),
        Member {
            destination: "SHA256SUMS".into(),
            payload: Payload::bytes(sums.into_bytes()),
        },
    );
    common
}

struct VolumeIdentity<'a> {
    bundle: &'a str,
    part: usize,
    parts: usize,
}

fn make_volume(identity: VolumeIdentity<'_>, members: Members, common: &Members) -> Result<Volume> {
    let name = format!(
        "{}-part{:02}-of{:02}.tar.gz",
        identity.bundle, identity.part, identity.parts
    );
    let members = volume_members(identity, members, common)?;
    Ok(Volume { name, members })
}

fn volume_members(
    identity: VolumeIdentity<'_>,
    mut members: Members,
    common: &Members,
) -> Result<Members> {
    let manifest = canonical_json(&json!({
        "schema": 1, "bundle": identity.bundle, "part": identity.part, "parts": identity.parts,
        "members": member_metadata(&members),
    }))?;
    let mut metadata = Members::new();
    metadata.insert(
        "VOLUME.json".into(),
        Member {
            destination: format!("metadata/volume-{:02}.json", identity.part),
            payload: Payload::bytes(manifest),
        },
    );
    if identity.part == 1 {
        metadata.extend(common.clone());
    }
    let metadata_bytes: u64 = metadata.values().map(|m| tar_cost(m.payload.size)).sum();
    ensure!(
        metadata_bytes + 10_240 <= METADATA_RESERVE,
        "Volume metadata exceeds the fixed reserve"
    );
    members.extend(metadata);
    let raw: u64 = members.values().map(|m| tar_cost(m.payload.size)).sum();
    ensure!(
        raw + end_padding(raw) <= RAW_VOLUME_CAP,
        "Raw volume exceeds its fixed cap"
    );
    Ok(members)
}

fn member_metadata(members: &Members) -> BTreeMap<&str, Value> {
    members.iter().map(|(name, member)| (name.as_str(), json!({
        "destination": member.destination, "bytes": member.payload.size, "sha256": member.payload.sha256,
    }))).collect()
}

pub fn source_paths(
    plan: &Plan,
    file: Option<&Path>,
    native: Option<&Path>,
    sidecar: Option<&Path>,
) -> Result<Sources> {
    let roots: BTreeMap<_, _> = [("file", file), ("native", native), ("sidecar", sidecar)]
        .into_iter()
        .filter_map(|(mode, path)| path.map(|path| (mode, path)))
        .collect();
    let needed: std::collections::BTreeSet<_> = plan
        .runtime
        .keys()
        .filter_map(|name| name.split_once('/').map(|(mode, _)| mode))
        .collect();
    ensure!(
        roots.keys().copied().eq(needed),
        "Specify exactly the selected bundle source directories"
    );
    let mut sources: BTreeMap<String, PathBuf> = BTreeMap::new();
    for name in plan.runtime.keys() {
        let (mode, basename) = name.split_once('/').context("Invalid source path")?;
        sources.insert(name.clone(), roots[mode].join(basename));
    }
    Ok(sources)
}
