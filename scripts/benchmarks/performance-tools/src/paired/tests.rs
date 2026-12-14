//! Paired orchestration and provenance checks with isolated receipt fixtures.
use super::*;
use crate::provenance::{BENCHMARK_TARGETS, digest_bytes, validate_provenance};
use serde_json::{Value, json};
use std::{cell::Cell, fs};

const BASE: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const CANDIDATE: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

struct Fixture {
    _directory: tempfile::TempDir,
    root: PathBuf,
    paired: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let directory = tempfile::tempdir().unwrap();
        let parent = directory.path().canonicalize().unwrap();
        let fixture = Self {
            root: parent.join("criterion"),
            paired: parent.join("tokenizer-paired"),
            _directory: directory,
        };
        fs::create_dir_all(&fixture.paired).unwrap();
        for name in NON_TOKENIZER_CASES {
            fixture.write_comparison(name, 0.01);
        }
        fixture.write_provenance(&json!({"base":fixture.record("base",BASE),"candidate":fixture.record("candidate",CANDIDATE)}));
        fixture
    }

    fn write_comparison(&self, name: &str, lower: f64) {
        for version in ["main", "new", "change"] {
            let path = self.root.join(name).join(version).join("estimates.json");
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            let data = if version == "change" {
                json!({"mean":{"confidence_interval":{"lower_bound":lower,"upper_bound":lower.max(0.03)}}})
            } else {
                json!({"mean":{"point_estimate":100.0}})
            };
            fs::write(path, data.to_string()).unwrap();
        }
    }

    fn record(&self, side: &str, revision: &str) -> Value {
        let directory = self
            .root
            .parent()
            .unwrap()
            .join("benchmark-builds")
            .join(side)
            .join(revision);
        fs::create_dir_all(&directory).unwrap();
        let mut artifacts = Vec::new();
        for name in BENCHMARK_TARGETS {
            let binary = directory.join(name);
            let bytes = format!("{side}{name}");
            fs::write(&binary, &bytes).unwrap();
            artifacts.push(json!({"path":binary,"target":name,"kind":["bench"],"sha256":digest_bytes(bytes.as_bytes())}));
        }
        json!({"source_revision":revision,"source_tree":revision,"target_dir":directory,
            "tracked_diff_sha256":digest_bytes(b""),"executables":artifacts})
    }

    fn write_provenance(&self, value: &Value) {
        fs::write(self.root.join("build-provenance.json"), value.to_string()).unwrap();
    }

    fn read_provenance(&self) -> Value {
        crate::read_json(&self.root.join("build-provenance.json")).unwrap()
    }

    fn omit_legacy_tokenizer(&self) -> Value {
        let mut data = self.read_provenance();
        for side in ["base", "candidate"] {
            executables(&mut data[side]).retain(|artifact| artifact["target"] != "tokenizer");
        }
        self.write_provenance(&data);
        data
    }

    fn comparison(&self, retained_only: bool) -> Comparison<'_> {
        Comparison {
            root: &self.root,
            paired: &self.paired,
            revisions: [BASE, CANDIDATE],
            retained_only,
        }
    }

    fn check(
        &self,
        retained_only: bool,
        tokenizer: impl Fn(&Path, [&str; 2]) -> Result<()>,
    ) -> Result<usize> {
        check_with(
            &self.comparison(retained_only),
            fixture_provenance,
            tokenizer,
        )
    }
}

fn fixture_provenance(root: &Path, revisions: [&str; 2], retained_only: bool) -> Result<()> {
    validate_provenance(root, revisions, retained_only, |revision| {
        Ok(revision.to_owned())
    })
}

fn executables(record: &mut Value) -> &mut Vec<Value> {
    record["executables"].as_array_mut().unwrap()
}

fn never_called(_: &Path, _: [&str; 2]) -> Result<()> {
    panic!("tokenizer validation must not be reached");
}

fn accepted(_: &Path, _: [&str; 2]) -> Result<()> {
    Ok(())
}

#[test]
fn test_retained_only_is_explicit_and_requires_paired_validation() {
    let fixture = Fixture::new();
    fixture.omit_legacy_tokenizer();
    let rejected = fixture.check(false, never_called).unwrap_err().to_string();
    assert!(rejected.contains("missing") && rejected.contains("tokenizer"));
    let count = Cell::new(0);
    assert_eq!(
        fixture
            .check(true, |path, revisions| {
                count.set(count.get() + 1);
                assert_eq!(path, fixture.paired);
                assert_eq!(revisions, [BASE, CANDIDATE]);
                Ok(())
            })
            .unwrap(),
        NON_TOKENIZER_CASES.len() + 2
    );
    assert_eq!(count.get(), 1);
    assert_eq!(
        fixture
            .check(true, |_, _| anyhow::bail!("invalid paired proof"))
            .unwrap_err()
            .to_string(),
        "invalid paired proof"
    );
}

#[test]
fn test_full_legacy_inventory_is_only_accepted_in_full_mode() {
    let fixture = Fixture::new();
    assert_eq!(
        fixture.check(false, accepted).unwrap(),
        NON_TOKENIZER_CASES.len() + 2
    );
    let rejected = fixture.check(true, never_called).unwrap_err().to_string();
    assert!(rejected.contains("unexpected") && rejected.contains("tokenizer"));
}

fn tamper_artifact(data: &mut Value, side: &str, changed: &str) {
    let record = &mut data[side];
    let directory = PathBuf::from(record["target_dir"].as_str().unwrap());
    let artifacts = executables(record);
    match changed {
        "missing" => {
            artifacts.pop();
        }
        "mismatch" if side == "base" => {
            artifacts.pop();
        }
        "extra-tokenizer" | "extra-bench" => {
            let name = if changed == "extra-tokenizer" {
                "tokenizer"
            } else {
                "extra"
            };
            let binary = directory.join(name);
            fs::write(&binary, b"extra").unwrap();
            artifacts.push(json!({"path":binary,"target":name,"kind":["bench"],"sha256":digest_bytes(b"extra")}));
        }
        "duplicate" => artifacts.push(artifacts[0].clone()),
        "aliased-path" => {
            artifacts[1]["path"] = artifacts[0]["path"].clone();
            artifacts[1]["sha256"] = artifacts[0]["sha256"].clone();
        }
        "wrong-kind" => {
            let mut duplicate = artifacts[0].clone();
            duplicate["kind"] = json!(["bin"]);
            artifacts.push(duplicate);
        }
        _ => {}
    }
}

#[test]
fn test_retained_inventory_rejects_missing_extra_and_ambiguous_artifacts() {
    let fixture = Fixture::new();
    let original = fixture.omit_legacy_tokenizer();
    for changed in [
        "missing",
        "extra-tokenizer",
        "extra-bench",
        "duplicate",
        "aliased-path",
        "wrong-kind",
        "mismatch",
    ] {
        let mut data = original.clone();
        for side in ["base", "candidate"] {
            tamper_artifact(&mut data, side, changed);
        }
        fixture.write_provenance(&data);
        assert!(fixture.check(true, never_called).is_err(), "{changed}");
    }
}

#[test]
fn test_frozen_cases_cannot_disappear_or_regress() {
    let fixture = Fixture::new();
    let benchmark = NON_TOKENIZER_CASES[0];
    assert_eq!(
        fixture.check(false, accepted).unwrap(),
        NON_TOKENIZER_CASES.len() + 2
    );
    for version in ["main", "new", "change"] {
        fs::remove_file(
            fixture
                .root
                .join(benchmark)
                .join(version)
                .join("estimates.json"),
        )
        .unwrap();
    }
    assert!(
        fixture
            .check(false, never_called)
            .unwrap_err()
            .to_string()
            .contains("missing")
    );
    fixture.write_comparison(benchmark, 0.050001);
    assert!(
        fixture
            .check(false, never_called)
            .unwrap_err()
            .to_string()
            .contains("regressions")
    );
}

#[test]
fn test_invalid_paired_report_never_falls_back_and_no_legacy_data() {
    let fixture = Fixture::new();
    assert!(
        fixture
            .check(false, |_, _| anyhow::bail!("invalid paired measurement"))
            .is_err()
    );
    for name in [
        "tokenizer_decode/decode_64_ids",
        "order-check/control/tokenizer_decode/decode_64_ids",
    ] {
        fixture.write_comparison(name, 0.01);
        assert!(
            fixture
                .check(false, never_called)
                .unwrap_err()
                .to_string()
                .contains("legacy tokenizer")
        );
        fs::remove_dir_all(fixture.root.join(name).parent().unwrap()).unwrap();
    }
}

#[test]
fn test_missing_or_changed_source_provenance_is_rejected() {
    let fixture = Fixture::new();
    let original = fixture.read_provenance();
    fs::remove_file(fixture.root.join("build-provenance.json")).unwrap();
    assert!(fixture.check(false, never_called).is_err());
    for changed in [
        "foreign_revision",
        "wrong_tree",
        "changed_binary",
        "missing_target",
        "dirty",
    ] {
        let mut data = original.clone();
        match changed {
            "foreign_revision" => data["base"]["source_revision"] = json!("c".repeat(40)),
            "wrong_tree" => data["base"]["source_tree"] = json!("c".repeat(40)),
            "changed_binary" => {
                data["candidate"]["executables"][0]["sha256"] = json!("0".repeat(64))
            }
            "missing_target" => {
                executables(&mut data["base"]).pop();
            }
            "dirty" => data["candidate"]["tracked_diff_sha256"] = json!("1".repeat(64)),
            _ => unreachable!(),
        }
        fixture.write_provenance(&data);
        assert!(fixture.check(false, never_called).is_err(), "{changed}");
    }
}

#[test]
fn test_invalid_revisions_and_nested_directories_fail() {
    let fixture = Fixture::new();
    let nested = fixture.root.join("paired");
    fs::create_dir_all(&nested).unwrap();
    for (revisions, paired) in [[&BASE[..39], CANDIDATE], [BASE, BASE], [BASE, CANDIDATE]]
        .into_iter()
        .zip([&fixture.paired, &fixture.paired, &nested])
    {
        let comparison = Comparison {
            root: &fixture.root,
            paired,
            revisions,
            retained_only: false,
        };
        assert!(
            check_with(
                &comparison,
                |_, _, _| panic!("provenance must not run"),
                never_called
            )
            .is_err()
        );
    }
}

mod shards;
