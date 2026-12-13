//! Speaker injection, exact alternate order and measurement output guards.
use super::*;

#[test]
fn test_probe_overlay_is_exact_and_collision_rejected() {
    let temp = tempfile::tempdir().unwrap();
    let module = temp.path().join(MODULE);
    fs::create_dir_all(module.parent().unwrap()).unwrap();
    fs::write(&module, b"original").unwrap();
    inject(temp.path(), b"harness").unwrap();
    assert_eq!(
        fs::read(module.with_file_name("speaker_revision_probe.rs")).unwrap(),
        b"harness"
    );
    assert_eq!(
        fs::read_to_string(&module).unwrap(),
        format!("original{OVERLAY}")
    );
    assert!(inject(temp.path(), b"overwrite").is_err());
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
            target: "gigastt_core".into(),
            kind: vec!["lib".into()],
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
