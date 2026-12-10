mod common;

use common::{Fixture, PAYLOAD, assert_notices};
use gigastt_notice_tools::{stage, verified_payloads};
use std::fs;

#[test]
fn test_staging_preserves_notice_bytes() {
    let fixture = Fixture::new();
    let target = fixture.root.join("stage");
    stage(&fixture.root, &target).unwrap();
    assert_notices(&target);
    assert_eq!(verified_payloads(&fixture.root).unwrap().len(), 5);
}

#[test]
fn test_missing_and_damaged_source_files_abort_before_staging() {
    let fixture = Fixture::new();
    let target = fixture.root.join("stage");
    for (name, _) in PAYLOAD {
        let file = fixture.source(name);
        let original = fs::read(&file).unwrap();
        fs::write(&file, b"corrupt").unwrap();
        assert!(stage(&fixture.root, &target).is_err());
        assert!(!target.exists());
        fs::remove_file(&file).unwrap();
        assert!(stage(&fixture.root, &target).is_err());
        assert!(!target.exists());
        fs::write(&file, original).unwrap();
    }
}

#[test]
fn test_package_version_checksum_and_duplicate_pins_fail_closed() {
    let fixture = Fixture::new();
    let lock = fixture.root.join("Cargo.lock");
    let original = fs::read_to_string(&lock).unwrap();
    for (package, version, title) in [
        ("opura", "0.2.14", "Opura"),
        ("syom", "0.10.3", "Syom"),
        ("unlace", "0.2.5", "Unlace"),
    ] {
        let entry = original
            .split("[[package]]")
            .find(|entry| entry.contains(&format!("name = \"{package}\"")))
            .unwrap();
        let bad_version = original.replace(
            &format!("name = \"{package}\"\nversion = \"{version}\""),
            &format!("name = \"{package}\"\nversion = \"0.0.0\""),
        );
        let checksum = entry
            .lines()
            .find(|line| line.starts_with("checksum = "))
            .unwrap();
        let bad_checksum = original.replace(checksum, "checksum = \"wrong\"");
        let duplicate = format!("{original}\n[[package]]{entry}");
        for changed in [bad_version, bad_checksum, duplicate] {
            fs::write(&lock, changed).unwrap();
            let result = verified_payloads(&fixture.root);
            let Err(error) = result else {
                panic!("accepted changed {package} pin")
            };
            assert!(
                error
                    .to_string()
                    .contains(&format!("{title} package pin differs"))
            );
        }
    }
}

#[test]
fn test_opura_only_historical_source_is_supported() {
    let fixture = Fixture::new();
    let lock = fixture.root.join("Cargo.lock");
    let original = fs::read_to_string(&lock).unwrap();
    let filtered = original
        .split("[[package]]")
        .filter(|entry| !entry.contains("name = \"syom\"") && !entry.contains("name = \"unlace\""))
        .collect::<Vec<_>>()
        .join("[[package]]");
    fs::write(&lock, filtered).unwrap();
    for folder in ["syom-0.10.3", "unlace-0.2.5"] {
        fs::remove_dir_all(fixture.source(&format!("notices/{folder}"))).unwrap();
    }
    let target = fixture.root.join("stage");
    stage(&fixture.root, &target).unwrap();
    assert_eq!(verified_payloads(&fixture.root).unwrap().len(), 2);
    for (name, _) in PAYLOAD {
        assert_eq!(
            target.join(name).exists(),
            name.starts_with("notices/opura")
        );
    }
}

#[test]
fn test_missing_opura_pin_is_rejected() {
    let fixture = Fixture::new();
    fs::write(fixture.root.join("Cargo.lock"), "version = 4\n").unwrap();
    assert!(verified_payloads(&fixture.root).is_err());
}

#[test]
fn test_stage_cli_requires_exactly_one_operation() {
    use std::process::Command;

    let binary = env!("CARGO_BIN_EXE_stage-opura-notices");
    assert!(
        Command::new(binary)
            .arg("--verify-only")
            .output()
            .unwrap()
            .status
            .success()
    );
    for arguments in [vec![], vec!["--verify-only", "unused"], vec!["--unknown"]] {
        let result = Command::new(binary).args(arguments).output().unwrap();
        assert_eq!(result.status.code(), Some(2));
    }
}
