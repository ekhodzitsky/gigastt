//! Strict multi-volume plan/metadata and atomic install regression coverage.

use gigastt_model_pack_tools::{
    archive::{METADATA_RESERVE, RAW_VOLUME_CAP, Sources, end_padding, header, tar_cost},
    catalogue::canonical_json,
    cli::installer_root,
    digest::{Payload, digest},
    filesystem::Verification,
    supplemental::{
        Plan, PlanMetadata, build_bundle, catalogue_plan, install_bundle, make_plan, read_index,
        reproduce_bundle, verify_installed,
    },
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

struct Fixture {
    temp: tempfile::TempDir,
    plan: Plan,
    sources: Sources,
}

impl Fixture {
    fn new() -> Self {
        let temp = tempfile::tempdir().unwrap();
        let mut runtime = BTreeMap::new();
        let mut sources = Sources::new();
        for (name, data) in [
            ("manifest.toml".to_owned(), b"family = \"test\"\n".to_vec()),
            (format!("{}.bin", "a".repeat(111)), vec![b'A'; 1400]),
            ("tensor.bin".to_owned(), vec![b'B'; 1600]),
        ] {
            let source = temp.path().join(&name);
            fs::write(&source, &data).unwrap();
            let destination = format!("file/{name}");
            let payload = Payload::pinned(data.len() as u64, &digest(&data)).unwrap();
            runtime.insert(destination.clone(), payload);
            sources.insert(destination, source);
        }
        let metadata = PlanMetadata {
            provenance: b"{\"source\":\"fixture\"}\n".to_vec(),
            license: b"fixture license\n".to_vec(),
        };
        let plan = make_plan("fixture-fp32-v1", runtime, metadata, 4096).unwrap();
        Self {
            temp,
            plan,
            sources,
        }
    }

    fn root(&self) -> &Path {
        self.temp.path()
    }

    fn build(&self) -> (PathBuf, String) {
        let index = build_bundle(&self.plan, &self.sources, &self.root().join("archives")).unwrap();
        let hash = digest(&fs::read(&index).unwrap());
        (index, hash)
    }

    fn install(&self, index: &Path, hash: &str, name: &str) -> anyhow::Result<PathBuf> {
        install_bundle(
            &self.plan,
            index,
            &self.root().join(name),
            &Verification {
                sha256: hash,
                signature: None,
            },
        )
    }
}

const QUALIFIED_CASES: [(&str, usize, u64, usize, &str); 4] = [
    (
        "gigaam-v4-ctc-fp32-cpu-v1",
        13,
        1_903_882_079,
        2,
        "59c588fc2305609b169ac4339203c351915e58e5ee118c9591a08423e7fa02de",
    ),
    (
        "gigaam-multilingual-v2-rnnt-fp32-cpu-file-v1",
        510,
        3_118_891_325,
        2,
        "d3ec161226ae4f8b2d5d1737f2ad1e9f610fd0de77334953707186b1d6a1858e",
    ),
    (
        "gigaam-multilingual-v2-rnnt-fp32-cpu-native-v1",
        545,
        3_119_282_506,
        2,
        "0ff9717ad9e43a399d0683617fd3cea3f6d7bb68880c39e6a7c68e942dc0dc44",
    ),
    (
        "gigaam-v4-vad-fp32-cpu-v1",
        1,
        8_052_754,
        1,
        "f4de432e6f83935217e61e965e301fc972d9f5f95e52837b25a83c8dfdbf4b3f",
    ),
];

#[test]
fn test_catalogue_plan_matches_all_published_pins_and_volume_counts() {
    let root = installer_root().join("gigaam-v4-supplemental-fp32-v1");
    for (bundle, files, bytes, parts, expected) in QUALIFIED_CASES {
        let plan = catalogue_plan(bundle, &root).unwrap();
        assert_eq!(plan.runtime.len(), files);
        assert_eq!(plan.runtime.values().map(|p| p.size).sum::<u64>(), bytes);
        assert_eq!(plan.volumes.len(), parts);
        assert_eq!(plan.trusted_plan_sha256, expected);
        for volume in plan.volumes {
            let raw = volume
                .members
                .values()
                .map(|m| tar_cost(m.payload.size))
                .sum::<u64>();
            assert!(raw + end_padding(raw) <= RAW_VOLUME_CAP);
            for (alias, member) in volume.members {
                assert_eq!(header(&alias, member.payload.size).unwrap().len(), 512);
            }
        }
    }
    assert!(catalogue_plan("gigaam-v4-rnnt-fp32-cpu-v1", &root).is_err());
    assert!(catalogue_plan("gigaam-v4-ctc-int8-cpu-v1", &root).is_err());
}

#[test]
fn test_legacy_volume_and_index_byte_identity_and_install() {
    let fixture = Fixture::new();
    assert_eq!(fixture.plan.volumes.len(), 2);
    assert_eq!(
        fixture.plan.trusted_plan_sha256,
        "dcbe3e8e6a7379e49855e00db6caf9de868557f1e2c7917867001f2bbce425ff"
    );
    let (index, hash) = fixture.build();
    assert_eq!(
        hash,
        "2e5b7f03423a70c0c9400ba05a0550ee8136ebece1d8f9d192c36bf3a99cba07"
    );
    let doc = read_index(
        &fixture.plan,
        &index,
        &Verification {
            sha256: &hash,
            signature: None,
        },
    )
    .unwrap();
    assert_legacy_rows(&doc);
    assert_eq!(
        reproduce_bundle(&fixture.plan, &fixture.sources, &index, &hash).unwrap(),
        doc
    );
    let destination = fixture.install(&index, &hash, "installed").unwrap();
    for (name, source) in &fixture.sources {
        assert_eq!(
            fs::read(destination.join(name)).unwrap(),
            fs::read(source).unwrap()
        );
    }
    assert!(destination.join("LICENSE-GigaAM").is_file());
    assert!(fixture.install(&index, &hash, "installed").is_err());
}

fn assert_legacy_rows(doc: &gigastt_model_pack_tools::supplemental::Index) {
    assert_eq!(doc.volumes[0].bytes, 728);
    assert_eq!(
        doc.volumes[0].sha256,
        "c5064f9ad26fd4e24ce2f4f7d2493f227d0fe666458e68e2fdc3d9d0839e4e93"
    );
    assert_eq!(doc.volumes[1].bytes, 351);
    assert_eq!(
        doc.volumes[1].sha256,
        "3be9dd88573f1cfb68d986816e66b0debc79edc63949838f884f52159129ff1a"
    );
}

#[test]
fn test_invalid_sources_and_destination_plan_are_rejected() {
    let fixture = Fixture::new();
    let path = &fixture.sources["file/tensor.bin"];
    fs::write(path, vec![b'C'; 1600]).unwrap();
    let output = fixture.root().join("rejected");
    assert!(build_bundle(&fixture.plan, &fixture.sources, &output).is_err());
    assert!(!output.exists());
    fs::remove_file(path).unwrap();
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&fixture.sources["file/manifest.toml"], path).unwrap();
        assert!(build_bundle(&fixture.plan, &fixture.sources, &output).is_err());
        assert!(!output.exists());
    }
    for name in [
        "file/../escape",
        "/abs",
        "file/sub/child",
        "unknown/model",
        "file/..",
        "file/a\\b",
    ] {
        let mut runtime = BTreeMap::new();
        runtime.insert(name.to_owned(), Payload::pinned(1, &digest(b"x")).unwrap());
        let metadata = PlanMetadata {
            provenance: b"{}".to_vec(),
            license: b"license".to_vec(),
        };
        assert!(
            make_plan(
                "fixture-v1",
                runtime,
                metadata,
                RAW_VOLUME_CAP - METADATA_RESERVE
            )
            .is_err()
        );
    }
}

#[test]
fn test_bad_index_schema_order_digest_and_canonical_form_are_rejected() {
    let fixture = Fixture::new();
    let (index, hash) = fixture.build();
    let doc: Value = serde_json::from_slice(&fs::read(&index).unwrap()).unwrap();
    let versions = invalid_indices(&doc);
    let bad = fixture.root().join("bad.json");
    for version in versions {
        let data = canonical_json(&version).unwrap();
        fs::write(&bad, &data).unwrap();
        assert_rejected_index(&fixture.plan, &bad, &digest(&data));
    }
    assert_rejected_index(&fixture.plan, &index, &"0".repeat(64));
    let pretty = serde_json::to_vec_pretty(&doc).unwrap();
    fs::write(&bad, &pretty).unwrap();
    assert_rejected_index(&fixture.plan, &bad, &digest(&pretty));
    assert_eq!(hash, digest(&fs::read(index).unwrap()));
}

fn assert_rejected_index(plan: &Plan, path: &Path, digest: &str) {
    assert!(
        read_index(
            plan,
            path,
            &Verification {
                sha256: digest,
                signature: None
            }
        )
        .is_err()
    );
}

fn invalid_indices(doc: &Value) -> Vec<Value> {
    let mut versions = Vec::new();
    let mut wrong = doc.clone();
    wrong["bundle"] = json!("other");
    versions.push(wrong);
    let mut reordered = doc.clone();
    reordered["volumes"].as_array_mut().unwrap().reverse();
    versions.push(reordered);
    let mut invalid = doc.clone();
    invalid["volumes"][0]["bytes"] = json!(true);
    versions.push(invalid);
    let mut invalid = doc.clone();
    invalid["volumes"][0]["sha256"] = Value::Null;
    versions.push(invalid);
    let mut unknown = doc.clone();
    unknown["unknown"] = json!(true);
    versions.push(unknown);
    versions
}

#[test]
fn test_missing_extra_corrupt_volumes_and_installed_closure() {
    let fixture = Fixture::new();
    let (index, hash) = fixture.build();
    let volume = index.parent().unwrap().join(&fixture.plan.volumes[1].name);
    let saved = fs::read(&volume).unwrap();
    fs::remove_file(&volume).unwrap();
    assert!(fixture.install(&index, &hash, "missing").is_err());
    for bytes in [
        [saved.as_slice(), b"extra"].concat(),
        saved[..saved.len() - 4].to_vec(),
    ] {
        fs::write(&volume, bytes).unwrap();
        assert!(fixture.install(&index, &hash, "damaged").is_err());
        assert!(!fixture.root().join("damaged").exists());
    }
    fs::write(&volume, saved).unwrap();
    let extra = index
        .parent()
        .unwrap()
        .join(format!("{}-part99-of99.tar.gz", fixture.plan.bundle));
    fs::write(&extra, b"unexpected").unwrap();
    assert!(fixture.install(&index, &hash, "extra-name").is_err());
    fs::remove_file(extra).unwrap();
    let destination = fixture.install(&index, &hash, "installed").unwrap();
    fs::create_dir(destination.join("extra-directory")).unwrap();
    assert!(verify_installed(&fixture.plan, &destination).is_err());
}
