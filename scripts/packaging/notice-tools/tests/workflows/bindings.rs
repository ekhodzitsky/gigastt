use super::*;
use std::io::Write;
use zip::{ZipArchive, ZipWriter, write::SimpleFileOptions};

fn binding_step(fixture: &Fixture, workflow: &str, operation: &str, name: &str) -> Output {
    let step = workflow_step(workflow, &format!("{operation} {name}"));
    run_workflow(&fixture.root, &step, &[("RUNNER_OS", "Linux")])
}

fn fixture_archive(target: &Path, source: &Path, prefix: &str) {
    fs::create_dir_all(target.parent().unwrap()).unwrap();
    let mut zip = ZipWriter::new(File::create(target).unwrap());
    let name = format!("{prefix}native.fixture");
    zip.start_file(&name, SimpleFileOptions::default()).unwrap();
    zip.write_all(b"native payload").unwrap();
    for (name, _) in PAYLOAD {
        zip.start_file(format!("{prefix}{name}"), SimpleFileOptions::default())
            .unwrap();
        zip.write_all(&fs::read(source.join(name)).unwrap())
            .unwrap();
    }
    zip.finish().unwrap();
    let mut zip = ZipArchive::new(File::open(target).unwrap()).unwrap();
    for (name, expected) in PAYLOAD {
        let mut data = Vec::new();
        zip.by_name(&format!("{prefix}{name}"))
            .unwrap()
            .read_to_end(&mut data)
            .unwrap();
        assert_eq!(original_digest(&data), expected);
    }
}

#[test]
fn test_aar_xcframework_and_wheel_packaging_steps() {
    let fixture = workflow_fixture();
    fs::create_dir_all(fixture.root.join("crates/gigastt-uniffi")).unwrap();
    for (workflow, name, stage, archive, prefix) in binding_cases() {
        assert_success(&binding_step(
            &fixture,
            workflow,
            "Stage Opura notices for",
            name,
        ));
        fixture_archive(
            &fixture.root.join(archive),
            &fixture.root.join(stage),
            prefix,
        );
        assert_success(&binding_step(
            &fixture,
            workflow,
            "Verify",
            &format!("{name} Opura notices"),
        ));
    }
}

fn binding_cases() -> [(
    &'static str,
    &'static str,
    &'static str,
    &'static str,
    &'static str,
); 3] {
    [
        (
            "android-aar",
            "AAR",
            "packaging/android/gigastt/src/main/assets",
            "packaging/android/gigastt/build/outputs/aar/gigastt-release.aar",
            "assets/",
        ),
        (
            "ios-xcframework",
            "xcframework",
            "GigasttFFI.xcframework",
            "GigasttFFI.xcframework.zip",
            "GigasttFFI.xcframework/",
        ),
        (
            "python-wheels",
            "wheel",
            "crates/gigastt-uniffi",
            "crates/gigastt-uniffi/dist/gigastt-2.23.0-py3-none-test.whl",
            "",
        ),
    ]
}

#[test]
fn test_binding_steps_reject_invalid_pins_and_support_old_sources() {
    let fixture = workflow_fixture();
    fs::create_dir_all(fixture.root.join("crates/gigastt-uniffi")).unwrap();
    for (workflow, name, _, _, _) in binding_cases() {
        invalid_pin_checks(&fixture, || {
            binding_step(&fixture, workflow, "Stage Opura notices for", name)
        });
    }
    fs::write(fixture.root.join("Cargo.lock"), "version = 4\n").unwrap();
    remove_notice_tools(&fixture.root);
    for (workflow, name, _, _, _) in binding_cases() {
        assert_success(&binding_step(
            &fixture,
            workflow,
            "Stage Opura notices for",
            name,
        ));
        assert_success(&binding_step(
            &fixture,
            workflow,
            "Verify",
            &format!("{name} Opura notices"),
        ));
    }
}

#[test]
fn test_wheel_manifest_includes_all_notice_directories() {
    let manifest =
        fs::read_to_string(repository_root().join("crates/gigastt-uniffi/pyproject.toml")).unwrap();
    let value: toml::Value = toml::from_str(&manifest).unwrap();
    let maturin = &value["tool"]["maturin"];
    assert_eq!(maturin["bindings"].as_str(), Some("uniffi"));
    let includes = maturin["include"].as_array().unwrap();
    for folder in ["opura-0.2.14", "syom-0.10.3", "unlace-0.2.5"] {
        let path = format!("notices/{folder}/*");
        assert!(
            includes
                .iter()
                .any(|item| item["path"].as_str() == Some(&path)
                    && item["format"].as_str() == Some("wheel"))
        );
    }
}

#[test]
fn test_tagged_android_source_requires_its_own_notice_tool() {
    let fixture = workflow_fixture();
    let stage = || binding_step(&fixture, "android-aar", "Stage Opura notices for", "AAR");
    let verify = || binding_step(&fixture, "android-aar", "Verify", "AAR Opura notices");
    for name in ["stage-opura-notices.py", "check-opura-zip-notices.py"] {
        fs::write(
            fixture.root.join("scripts").join(name),
            "raise SystemExit('fixture legacy notice tool')\n",
        )
        .unwrap();
    }
    assert_success(&stage());
    let (_, _, stage_dir, archive, prefix) = binding_cases()[0];
    fixture_archive(
        &fixture.root.join(archive),
        &fixture.root.join(stage_dir),
        prefix,
    );
    assert_success(&verify());
    fs::remove_dir_all(fixture.root.join("scripts/packaging/notice-tools")).unwrap();
    for result in [stage(), verify()] {
        assert!(!result.status.success());
        assert!(String::from_utf8_lossy(&result.stderr).contains("fixture legacy notice tool"));
    }
}
