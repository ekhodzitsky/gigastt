//! Exact declared/built inventory and measurement routing without models.
use super::*;
use crate::build::{Executable, FileIdentity};
use std::cell::Cell;

mod shards;

const BASE: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const CANDIDATE: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

fn metadata(names: Vec<String>) -> Value {
    let targets = names
        .into_iter()
        .map(|name| json!({"name":name,"kind":["bench"]}))
        .collect::<Vec<_>>();
    json!({"packages":[{"name":"gigastt-core","targets":targets}]})
}

#[test]
fn test_paired_build_exact_seven_and_manifest_preflight() {
    let calls = Cell::new(0);
    for source in [Path::new("base"), Path::new("candidate")] {
        let args = build_args_with(source, Some(&RETAINED_BENCHMARKS), &|path| {
            calls.set(calls.get() + 1);
            assert_eq!(path, source);
            names_from_metadata(&metadata(legacy_names().into_iter().collect()))
        })
        .unwrap();
        let mut expected = [
            "bench",
            "-p",
            "gigastt-core",
            "--locked",
            "--features",
            "__internals",
            "--no-run",
        ]
        .map(str::to_owned)
        .to_vec();
        for name in RETAINED_BENCHMARKS {
            expected.extend(["--bench".into(), name.into()]);
        }
        assert_eq!(args, expected);
    }
    assert_eq!(calls.get(), 2);
}

#[test]
fn test_changed_or_duplicate_manifest_benchmark_inventory_fails_closed() {
    for change in ["missing-tokenizer", "missing", "extra", "duplicate"] {
        let mut names = legacy_names().into_iter().collect::<Vec<_>>();
        match change {
            "missing-tokenizer" => names.retain(|name| name != "tokenizer"),
            "missing" => {
                names.pop();
            }
            "extra" => names.push("new_bench".into()),
            "duplicate" => names.push("mel".into()),
            _ => unreachable!(),
        }
        assert!(
            build_args_with(Path::new("source"), Some(&RETAINED_BENCHMARKS), &|_| {
                names_from_metadata(&metadata(names.clone()))
            })
            .is_err()
        );
    }
    let args = build_args_with(Path::new("source"), None, &|_| {
        panic!("legacy builds don't filter metadata")
    })
    .unwrap();
    assert_eq!(
        args,
        [
            "bench",
            "-p",
            "gigastt-core",
            "--locked",
            "--features",
            "__internals",
            "--no-run"
        ]
    );
}

struct Fixture {
    _directory: tempfile::TempDir,
    root: PathBuf,
    sources: [PathBuf; 2],
    reports: PathBuf,
    paired: PathBuf,
    shadow: PathBuf,
    records: [BuildRecord; 2],
}

impl Fixture {
    fn new() -> Self {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().canonicalize().unwrap();
        let sources = ROLES.map(|role| root.join(role));
        let reports = root.join("criterion");
        let paired = root.join("tokenizer-paired");
        let shadow = root.join("tokenizer-shadow");
        let records = [
            record(&root, "base", BASE),
            record(&root, "candidate", CANDIDATE),
        ];
        Self {
            _directory: directory,
            root,
            sources,
            reports,
            paired,
            shadow,
            records,
        }
    }

    fn paths(&self, paired: bool, shadow: bool) -> MeasurementPaths {
        MeasurementPaths {
            reports: self.reports.clone(),
            paired: paired.then(|| self.paired.clone()),
            shadow: shadow.then(|| self.shadow.clone()),
            shard: None,
        }
    }

    fn plan(&self, paired: bool, shadow: bool) -> Result<BenchmarkPlan> {
        BenchmarkPlan::new(
            &self.records,
            self.sources.each_ref().map(PathBuf::as_path),
            &self.paths(paired, shadow),
        )
    }

    fn omit_tokenizer(&mut self) {
        for record in &mut self.records {
            record
                .executables
                .retain(|artifact| artifact.target != "tokenizer");
        }
    }
}

fn record(root: &Path, role: &str, revision: &str) -> BuildRecord {
    let target = root.join("builds").join(role).join(revision);
    let executables = legacy_names()
        .into_iter()
        .map(|name| Executable {
            file: FileIdentity {
                path: target.join(&name),
                sha256: String::new(),
            },
            target: name,
            kind: vec!["bench".into()],
            test: false,
            fresh: false,
        })
        .collect();
    BuildRecord {
        source_revision: revision.into(),
        source_tree: String::new(),
        tracked_diff_sha256: String::new(),
        target_dir: target,
        executables,
        injected_harness_sha256: None,
        measured_binary_sha256: None,
    }
}

#[test]
fn test_retained_inventory_rejects_missing_extra_duplicate_and_mismatch() {
    for problem in ["duplicate", "tokenizer", "new_bench", "missing", "mismatch"] {
        let mut fixture = Fixture::new();
        fixture.omit_tokenizer();
        for (index, record) in fixture.records.iter_mut().enumerate() {
            match problem {
                "duplicate" => record.executables.push(record.executables[0].clone()),
                "missing" => {
                    record.executables.pop();
                }
                "mismatch" if index == 0 => {
                    record.executables.pop();
                }
                "mismatch" => {}
                other => {
                    let mut artifact = record.executables[0].clone();
                    artifact.target = other.into();
                    record.executables.push(artifact);
                }
            }
        }
        assert!(fixture.plan(true, false).is_err(), "{problem}");
    }
}

#[test]
fn test_historical_and_shadow_require_legacy_tokenizer_artifact() {
    let mut fixture = Fixture::new();
    fixture.omit_tokenizer();
    assert!(fixture.plan(false, false).is_err());
    assert!(fixture.plan(true, true).is_err());
}

#[test]
fn test_paired_route_exact_non_tokenizer_targets_and_no_fallback() {
    let mut fixture = Fixture::new();
    fixture.omit_tokenizer();
    let plan = fixture.plan(true, false).unwrap();
    assert_eq!(plan.ordinary.len(), 7);
    for (pair, name) in plan.ordinary.iter().zip(RETAINED_BENCHMARKS) {
        assert_eq!(pair.first.file_name().unwrap(), name);
        assert_eq!(pair.reports, fixture.reports);
        assert_eq!(pair.first_source, fixture.sources[0]);
        assert_eq!(pair.second_source, fixture.sources[1]);
    }
    let calls = Cell::new(0);
    let result = plan.execute_with(
        &mut |_| {
            calls.set(calls.get() + 1);
            Ok(())
        },
        &mut |paired| {
            assert_eq!(paired.revisions, [BASE, CANDIDATE]);
            assert_eq!(paired.output, fixture.paired);
            assert_eq!(paired.sources, fixture.sources);
            assert_eq!(
                paired.targets,
                fixture
                    .records
                    .each_ref()
                    .map(|record| record.target_dir.clone())
            );
            anyhow::bail!("invalid paired measurement")
        },
    );
    assert!(result.is_err());
    assert_eq!(calls.get(), 7);
}

#[test]
fn test_historical_and_explicit_shadow_measurement_order() {
    let fixture = Fixture::new();
    for paired in [false, true] {
        let plan = fixture.plan(paired, paired).unwrap();
        let reports = if paired {
            &fixture.shadow
        } else {
            &fixture.reports
        };
        assert_eq!(plan.ordinary.len(), 10);
        assert_eq!(plan.ordinary[0].reports, *reports);
        assert_eq!(
            plan.ordinary[1].reports,
            reports.join("order-check/reverse")
        );
        assert_eq!(
            plan.ordinary[2].reports,
            reports.join("order-check/control")
        );
        assert_eq!(plan.ordinary[0].first.file_name().unwrap(), "tokenizer");
        assert_eq!(plan.ordinary[1].first_source, fixture.sources[1]);
        assert_eq!(plan.ordinary[2].second_source, fixture.sources[0]);
        assert_eq!(plan.ordinary[1].scope, plan::Scope::ShortTokenizer);
        assert_eq!(plan.ordinary[2].scope, plan::Scope::ShortTokenizer);
        assert_eq!(plan.ordinary[0].scope, plan::Scope::Whole);
        assert_eq!(plan.paired.is_some(), paired);
    }
}

#[test]
fn test_measurement_dirs_empty_nonoverlapping_and_shadow_explicit() {
    let fixture = Fixture::new();
    fixture.paths(true, true).validate().unwrap();
    assert!(fixture.paths(false, true).validate().is_err());
    for pair in [
        [&fixture.reports, &fixture.reports],
        [&fixture.reports, &fixture.root],
    ] {
        assert!(separate_empty_directories(&pair.map(PathBuf::as_path)).is_err());
    }
    assert!(
        separate_empty_directories(&[&fixture.reports, &fixture.reports.join("nested")]).is_err()
    );
    fs::create_dir(&fixture.paired).unwrap();
    fs::write(fixture.paired.join("prior.json"), b"stale report").unwrap();
    assert!(fixture.paths(true, false).validate().is_err());
}

#[test]
fn test_final_hash_recheck_after_paired_measurement() {
    let mut fixture = Fixture::new();
    fixture.omit_tokenizer();
    fs::create_dir(&fixture.reports).unwrap();
    for record in &mut fixture.records {
        fs::create_dir_all(&record.target_dir).unwrap();
        for artifact in &mut record.executables {
            fs::write(&artifact.file.path, artifact.target.as_bytes()).unwrap();
            artifact.file =
                build::executable_record(&artifact.file.path, &record.target_dir).unwrap();
        }
    }
    let binary = fixture.records[1].executables[0].file.path.clone();
    let paths = fixture.paths(true, false);
    let result = measure_and_verify(
        &fixture.records,
        fixture.sources.each_ref().map(PathBuf::as_path),
        &paths,
        &mut |plan| {
            plan.execute_with(&mut |_| Ok(()), &mut |_| {
                fs::write(&binary, b"changed")?;
                Ok(())
            })
        },
    );
    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("changed after provenance")
    );
}
