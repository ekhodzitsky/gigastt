//! Live artifact identity, current build receipt and scoped copy regressions.
use super::source::Fixture as SourceFixture;
use crate::{
    EXAMPLE, EXPECTED_STATUS, MANIFEST, OVERLAY, ROLES, WRAPPER_SHA, digest,
    identity::{build_command, copy_directory, file_record},
    receipts::provenance::Validation,
    write_json,
};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};

struct Fixture {
    source: SourceFixture,
    output: PathBuf,
    runner: Value,
    provenance: Value,
    paths: [PathBuf; 3],
}

impl Fixture {
    fn new() -> Self {
        let source =
            SourceFixture::new("[profile.release]\nlto=true\ncodegen-units=1\nstrip=true\n");
        let output = source._temp.path().join("report");
        fs::create_dir(&output).unwrap();
        let runner = json!({"GITHUB_RUN_ID":"123","GITHUB_RUN_ATTEMPT":"1"});
        let mut provenance = json!({});
        let mut libs = Vec::new();
        for role in ROLES {
            let record = role_record(&source, &output, &runner, role);
            libs.push(PathBuf::from(record["library"]["path"].as_str().unwrap()));
            provenance[role] = record;
        }
        let duplicate = libs[0].with_file_name("duplicate.so");
        fs::write(&duplicate, b"base").unwrap();
        write_json(
            &output.join("duplicate.json"),
            &file_record(&duplicate).unwrap(),
        )
        .unwrap();
        write_json(&output.join("build-provenance.json"), &provenance).unwrap();
        let paths = [libs.remove(0), duplicate, libs.remove(0)];
        Self {
            source,
            output,
            runner,
            provenance,
            paths,
        }
    }

    fn validate(&self) -> anyhow::Result<[PathBuf; 3]> {
        let repository = self.source.repo();
        let revisions = [self.source.revision.as_str(); 2];
        let validation = Validation {
            repository: &repository,
            output: &self.output,
            revisions,
            runner: &self.runner,
        };
        validation.run(&|_| Ok(("fixture".into(), closure())))
    }

    fn write(&self, provenance: &Value) {
        write_json(&self.output.join("build-provenance.json"), provenance).unwrap();
    }
}

fn closure() -> Value {
    json!({"/lib/test":"c".repeat(64)})
}

fn write_data(path: &Path, bytes: &[u8]) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, bytes).unwrap();
}

fn cargo_receipt(source: &Path, built: &Path) -> Value {
    json!({"reason":"compiler-artifact","manifest_path":source.join(MANIFEST),
        "target":{"name":"tokenizer_crossover","src_path":source.join(EXAMPLE),"kind":["example"],
            "crate_types":["cdylib"],"required-features":["__internals"]},
        "filenames":[built],"features":["__internals"],"fresh":true,
        "profile":{"opt_level":"3","debug_assertions":false}})
}

fn write_role_receipts(output: &Path, role: &str, artifact: &Value) {
    fs::write(
        output.join(format!("{role}-build.jsonl")),
        format!(
            "{artifact}\n{}\n",
            json!({"reason":"build-finished","success":true})
        ),
    )
    .unwrap();
    for phase in ["before", "after"] {
        fs::write(
            output.join(format!("{role}-status-{phase}.nul")),
            EXPECTED_STATUS,
        )
        .unwrap();
    }
    fs::write(output.join(format!("{role}-status-restored.nul")), b"").unwrap();
    for suffix in ["build.log", "elf.txt"] {
        fs::write(output.join(format!("{role}-{suffix}")), b"fixture").unwrap();
    }
}

fn role_record(fixture: &SourceFixture, output: &Path, runner: &Value, role: &str) -> Value {
    let repo = fixture.repo();
    let revision = &fixture.revision;
    let source = fixture
        .root
        .parent()
        .unwrap()
        .join(format!("fixture-{role}"));
    let target = repo.expected_target(role, revision).unwrap();
    let built = target.join("release/examples/libtokenizer_crossover.so");
    let library = copy_directory(&target, runner)
        .unwrap()
        .join(format!("{role}.so"));
    write_data(&built, role.as_bytes());
    write_data(&library, role.as_bytes());
    let artifact = cargo_receipt(&source, &built);
    write_role_receipts(output, role, &artifact);
    let mut manifest = repo.from_revision(revision, MANIFEST).unwrap();
    manifest.extend(OVERLAY);
    let mut record = repo.source_identity(revision).unwrap();
    let fields = json!({"source_dir":source,"target_dir":target,"overlay_manifest_sha256":digest(&manifest),
        "wrapper_sha256":WRAPPER_SHA,"command":build_command(&source,&target).unwrap(),
        "cargo_artifact":artifact,"built":file_record(&built).unwrap(),"library":file_record(&library).unwrap(),
        "dynamic_dependencies":"fixture","dynamic_sha256":closure()});
    for (key, value) in fields.as_object().unwrap() {
        record[key] = value.clone();
    }
    record
}

#[test]
fn test_rehashed_actual_artifact_and_exact_receipt() {
    let fixture = Fixture::new();
    assert_eq!(fixture.validate().unwrap(), fixture.paths);
    fs::write(&fixture.paths[2], b"mutated").unwrap();
    assert!(fixture.validate().is_err());
}

#[test]
fn test_wrong_build_command_and_raw_status_rejected() {
    let fixture = Fixture::new();
    let mut wrong = fixture.provenance.clone();
    wrong["base"]["command"][0] = json!("wrong");
    fixture.write(&wrong);
    assert!(fixture.validate().is_err());
    fixture.write(&fixture.provenance);
    fs::write(fixture.output.join("base-status-after.nul"), b"wrong").unwrap();
    assert!(fixture.validate().is_err());
}

#[test]
fn test_fresh_artifact_valid_but_missing_current_cargo_json_rejected() {
    let fixture = Fixture::new();
    assert_eq!(fixture.provenance["base"]["cargo_artifact"]["fresh"], true);
    fixture.validate().unwrap();
    fs::write(
        fixture.output.join("base-build.jsonl"),
        format!("{}\n", json!({"reason":"build-finished","success":true})),
    )
    .unwrap();
    assert!(fixture.validate().is_err());
}

#[test]
fn test_old_run_copy_cannot_substitute_current_scope() {
    let fixture = Fixture::new();
    let repo = fixture.source.repo();
    let target = repo
        .expected_target("base", &fixture.source.revision)
        .unwrap();
    let old = copy_directory(
        &target,
        &json!({"GITHUB_RUN_ID":"122","GITHUB_RUN_ATTEMPT":"1"}),
    )
    .unwrap()
    .join("base.so");
    write_data(&old, b"base");
    fixture.validate().unwrap();
    let mut wrong = fixture.provenance.clone();
    wrong["base"]["library"] = file_record(&old).unwrap();
    fixture.write(&wrong);
    assert!(fixture.validate().is_err());
}

#[test]
fn test_missing_elf_receipt_and_wrong_duplicate_rejected() {
    let fixture = Fixture::new();
    let elf = fixture.output.join("base-elf.txt");
    fs::remove_file(&elf).unwrap();
    assert!(fixture.validate().is_err());
    fs::write(&elf, b"fixture").unwrap();
    fs::write(&fixture.paths[1], b"wrong").unwrap();
    assert!(fixture.validate().is_err());
}
