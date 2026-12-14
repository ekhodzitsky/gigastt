//! Speaker injection, exact alternate order and measurement output guards.
use super::*;

fn fixture() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let core = dir.path().join("crates/gigastt-core");
    fs::create_dir_all(core.join("tests")).unwrap();
    let root = crate::repository_root()
        .unwrap()
        .join("crates/gigastt-core");
    for file in [
        "lib.rs",
        "inference/mod.rs",
        "inference/diarization.rs",
        "inference/diarization/speaker.rs",
        "runtime/ort/factory.rs",
        "inference/diarization/model_tests.rs",
    ] {
        let path = core.join("src").join(file);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::copy(root.join("src").join(file), path).unwrap();
    }
    dir
}

#[test]
fn test_probe_overlay_is_exact_and_collision_rejected() {
    let dir = fixture();
    let source = dir.path();
    let core = source.join("crates/gigastt-core");
    let oracle = core.join("src/inference/diarization/model_tests.rs");
    let before = fs::read(&oracle).unwrap();
    inject(source, &overlay::driver(b"// original harness\n")).unwrap();
    assert_eq!(fs::read(oracle).unwrap(), before);
    let probe = core.join("tests/speaker_revision.rs");
    let body = fs::read_to_string(&probe).unwrap();
    assert!(body.contains("mod model_tests;"));
    assert!(body.contains("// original harness\n"));
    assert!(inject(source, b"overwrite").is_err());
    assert_eq!(fs::read_to_string(probe).unwrap(), body);
}

#[test]
fn test_probe_refuses_an_unrecognized_loader_boundary() {
    let dir = fixture();
    let module = dir
        .path()
        .join("crates/gigastt-core/src/inference/diarization.rs");
    fs::write(module, "mod changed;").unwrap();
    assert!(inject(dir.path(), b"// probe").is_err());
}

#[test]
fn test_seven_alternating_measurement_pairs() {
    let schedule = measurement_schedule().collect::<Vec<_>>();
    assert_eq!(schedule.len(), 14);
    for (round, indexes) in schedule.chunks(2).enumerate() {
        let expected = if round % 2 == 0 { [0, 1] } else { [1, 0] };
        for (entry, side) in indexes.iter().zip(expected) {
            assert_eq!(entry.0.index, round);
            assert_eq!(entry.1, side);
            assert_eq!(entry.0.label, ROLES[side]);
        }
    }
}

#[test]
fn test_missing_duplicate_and_invalid_speaker_records_fail_closed() {
    let good = r#"noise
speaker revision {"embedding_seconds":0.01,"peak_rss_kib":100}
test done"#;
    let record = measurement_record(good, "base").unwrap();
    assert_eq!(record["peak_rss_kib"], 100);
    assert!(measurement_record("no measurement", "base").is_err());
    assert!(measurement_record(&format!("{good}\n{good}"), "candidate").is_err());
    assert!(measurement_record("speaker revision {bad json}", "base").is_err());
}

fn probe_record(file: build::FileIdentity, target: &Path) -> BuildRecord {
    BuildRecord {
        source_revision: "a".repeat(40),
        source_tree: "b".repeat(40),
        tracked_diff_sha256: "c".repeat(64),
        target_dir: target.to_path_buf(),
        executables: vec![build::Executable {
            file,
            target: "speaker_revision".into(),
            kind: vec!["test".into()],
            test: true,
            fresh: false,
        }],
        injected_harness_sha256: None,
        measured_binary_sha256: None,
    }
}

#[test]
fn test_copied_probe_hash_matches_build_receipt() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let target = root.join("target");
    fs::create_dir_all(&target).unwrap();
    let executable = target.join("probe");
    fs::write(&executable, b"correct binary").unwrap();
    let file = executable_record(&executable, &target).unwrap();
    let mut record = probe_record(file, &target);
    let role = Role {
        name: "base",
        source: &root,
        revision: &record.source_revision.clone(),
        target,
        log: root.join("log"),
        copy: root.join("copy"),
    };
    record.executables[0].fresh = true;
    assert!(copy_probe(&role, &mut record).is_err());
    record.executables[0].fresh = false;
    record.executables[0].target = "wrong".into();
    assert!(copy_probe(&role, &mut record).is_err());
    record.executables[0].target = "speaker_revision".into();
    let probe = copy_probe(&role, &mut record).unwrap();
    assert_eq!(
        record.measured_binary_sha256.as_deref(),
        Some(probe.sha256.as_str())
    );
    probe.verify().unwrap();
    fs::write(&executable, b"mutated").unwrap();
    assert!(copy_probe(&role, &mut record).is_err());
    fs::write(&probe.path, b"mutated copy").unwrap();
    assert!(probe.verify().is_err());
}
