//! Reconstruct and verify the real signed release indices without downloading model files.

use gigastt_model_pack_tools::{
    cli::installer_root,
    digest::digest,
    filesystem::{Signature, Verification},
    supplemental::{VolumeRow, catalogue_plan, encode_index, read_index},
};
use serde_json::Value;
use std::fs;

fn release_manifest() -> Value {
    let root = installer_root();
    let adjacent = root.join("v4-release-manifest.json");
    let path = if adjacent.is_file() {
        adjacent
    } else {
        root.join("../../../models/v4-release-manifest.json")
    };
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn release_rows(release: &Value) -> Vec<&Value> {
    release["bundles"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|bundle| bundle.get("index").is_some())
        .collect()
}

fn reconstruct(bundle: &Value) -> (String, Vec<u8>) {
    let id = bundle["id"].as_str().unwrap();
    let plan =
        catalogue_plan(id, &installer_root().join("gigaam-v4-supplemental-fp32-v1")).unwrap();
    assert_eq!(plan.trusted_plan_sha256, bundle["trusted_plan_sha256"]);
    let rows: Vec<VolumeRow> = serde_json::from_value(bundle["volumes"].clone()).unwrap();
    let raw = encode_index(&plan, rows).unwrap();
    assert_eq!(raw.len() as u64, bundle["index"]["bytes"].as_u64().unwrap());
    assert_eq!(digest(&raw), bundle["index"]["sha256"].as_str().unwrap());
    (id.to_owned(), raw)
}

#[test]
fn test_all_published_index_bytes_match_release_sha256() {
    let release = release_manifest();
    for row in release_rows(&release) {
        reconstruct(row);
    }
}

#[test]
#[ignore = "requires local minisign executable"]
fn test_all_published_index_signatures_verify_exact_reconstructed_bytes() {
    let release = release_manifest();
    let temp = tempfile::tempdir().unwrap();
    let root = installer_root();
    for row in release_rows(&release) {
        let (id, raw) = reconstruct(row);
        let name = row["index"]["name"].as_str().unwrap();
        let index = temp.path().join(name);
        fs::write(&index, &raw).unwrap();
        let signature = Signature {
            signature: root.join(format!("{name}.minisig")),
            public_key: root.join("gigastt-release-minisign.pub"),
        };
        let plan = catalogue_plan(&id, &root.join("gigaam-v4-supplemental-fp32-v1")).unwrap();
        let pin = Verification {
            sha256: row["index"]["sha256"].as_str().unwrap(),
            signature: Some(&signature),
        };
        read_index(&plan, &index, &pin).unwrap();
    }
}
