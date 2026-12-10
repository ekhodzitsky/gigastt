//! Load exactly qualified supplemental profiles and external tensor inventories.

use super::plan::{Plan, PlanMetadata, make_plan, strict_name};
use crate::model_pack::{
    archive::{METADATA_RESERVE, RAW_VOLUME_CAP},
    catalogue::{canonical_json, exact_fields, number, object, read_small, text},
    digest::{Payload, digest},
    filesystem::parent,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::Path};

pub(crate) const INDEX_CAP: usize = 64 * 1024;

type Runtime = BTreeMap<String, Payload>;

pub fn catalogue_plan(bundle: &str, root: &Path) -> Result<Plan> {
    let catalog: Value =
        serde_json::from_slice(&read_small(&root.join("catalogue.json"), INDEX_CAP)?)?;
    ensure!(
        catalog["schema"].as_u64() == Some(1),
        "Unknown supplemental FP32 bundle"
    );
    let config = catalog["bundles"]
        .get(bundle)
        .context("Unknown supplemental FP32 bundle")?;
    let notice = &catalog["license"];
    let (license, _) = read_pinned_metadata(&parent(root).join("licences"), notice, INDEX_CAP)?;
    let runtime = runtime_from_config(root, config)?;
    let provenance = canonical_json(&json!({
        "catalogue_schema": 1, "bundle": bundle, "qualified_runtime": catalog["qualified_runtime"],
        "profile": config, "license": notice,
    }))?;
    let plan = make_plan(
        bundle,
        runtime,
        PlanMetadata {
            provenance,
            license,
        },
        RAW_VOLUME_CAP - METADATA_RESERVE,
    )?;
    ensure!(
        plan.volumes.len() as u64 == number(config, "volumes")?,
        "Unexpected deterministic volume count"
    );
    Ok(plan)
}

fn runtime_from_config(root: &Path, config: &Value) -> Result<Runtime> {
    let mut runtime = Runtime::new();
    if let Some(profiles) = config.get("profiles") {
        for (mode, row) in object(profiles)? {
            insert_profile(root, Profile { mode, row, config }, &mut runtime)?;
        }
    }
    if let Some(sidecar) = config.get("sidecar") {
        ensure!(
            runtime.is_empty(),
            "Sidecar cannot masquerade as a file or native pack"
        );
        put_unique(
            &mut runtime,
            format!("sidecar/{}", strict_name(text(sidecar, "file")?)?),
            pinned_fields(sidecar)?,
        )?;
    }
    ensure!(
        runtime.len() as u64 == number(config, "runtime_files")?
            && runtime.values().map(|x| x.size).sum::<u64>() == number(config, "runtime_bytes")?,
        "Trusted runtime inventory count/size mismatch"
    );
    Ok(runtime)
}

struct Profile<'a> {
    mode: &'a str,
    row: &'a Value,
    config: &'a Value,
}

fn insert_profile(root: &Path, profile: Profile<'_>, runtime: &mut Runtime) -> Result<()> {
    let (descriptor, entry) = read_pinned_metadata(root, &profile.row["descriptor"], INDEX_CAP)?;
    let model: toml::Value = toml::from_str(std::str::from_utf8(&descriptor)?)?;
    let model = serde_json::to_value(model)?;
    validate_profile(&profile, &model)?;
    put_unique(runtime, format!("{}/manifest.toml", profile.mode), entry)?;
    for art in object(&model["artifacts"])?.values() {
        let name = strict_name(text(art, "file")?)?;
        put_unique(
            runtime,
            format!("{}/{name}", profile.mode),
            pinned_fields(art)?,
        )?;
    }
    if let Some(index) = model.get("encoder_external_index") {
        insert_external(root, &profile, index, runtime)?;
    } else {
        exact_fields(profile.row, &["descriptor"])?;
    }
    Ok(())
}

fn validate_profile(profile: &Profile<'_>, model: &Value) -> Result<()> {
    let mode = text(model, "mode")?;
    ensure!(
        matches!(
            (profile.mode, mode),
            ("file", "full_context") | ("native", "streaming")
        ) && model["family"] == profile.config["family"]
            && model["head"] == profile.config["head"]
            && model["precision"] == "fp32"
            && model["provider"] == "cpu",
        "Trusted profile descriptor does not match bundle"
    );
    ensure!(
        model["provenance"] == profile.config["provenance"]
            && model["styles"] == json!(["raw", "e2e"]),
        "Trusted profile provenance/style mismatch"
    );
    Ok(())
}

fn insert_external(
    root: &Path,
    profile: &Profile<'_>,
    index: &Value,
    runtime: &mut Runtime,
) -> Result<()> {
    let (raw, pin) = read_pinned_metadata(root, &profile.row["external_index"], 256 * 1024)?;
    ensure!(
        number(index, "bytes")? == pin.size && text(index, "sha256")? == pin.sha256,
        "Trusted external index differs from runtime manifest"
    );
    put_unique(
        runtime,
        format!("{}/{}", profile.mode, strict_name(text(index, "file")?)?),
        pin,
    )?;
    let external: Value = serde_json::from_slice(&raw)?;
    let entries = object(&external)?;
    let mut total = 0u64;
    for (name, value) in entries {
        let entry = pinned(value)?;
        total = total
            .checked_add(entry.size)
            .context("External inventory size overflow")?;
        put_unique(
            runtime,
            format!("{}/{}", profile.mode, strict_name(name)?),
            entry,
        )?;
    }
    ensure!(
        entries.len() as u64 == number(profile.row, "external_count")?
            && total == number(profile.row, "external_bytes")?,
        "Trusted external inventory count/size mismatch"
    );
    Ok(())
}

fn pinned(row: &Value) -> Result<Payload> {
    exact_fields(row, &["bytes", "sha256"])?;
    pinned_fields(row)
}

fn pinned_fields(row: &Value) -> Result<Payload> {
    let bytes = number(row, "bytes")?;
    ensure!(
        bytes > 0 && bytes <= RAW_VOLUME_CAP,
        "Invalid trusted payload size/digest"
    );
    Payload::pinned(bytes, text(row, "sha256")?)
}

fn read_pinned_metadata(root: &Path, row: &Value, cap: usize) -> Result<(Vec<u8>, Payload)> {
    exact_fields(row, &["file", "bytes", "sha256"])?;
    let name = strict_name(text(row, "file")?)?;
    let entry = pinned_fields(row)?;
    let data = read_small(&root.join(name), cap)?;
    ensure!(
        data.len() as u64 == entry.size && digest(&data) == entry.sha256,
        "Pinned metadata digest mismatch: {name}"
    );
    Ok((data, entry))
}

fn put_unique(runtime: &mut Runtime, name: String, entry: Payload) -> Result<()> {
    ensure!(
        !runtime.contains_key(&name),
        "Duplicate trusted destination: {name}"
    );
    runtime.insert(name, entry);
    Ok(())
}
