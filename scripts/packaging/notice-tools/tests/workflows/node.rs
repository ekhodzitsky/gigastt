use super::*;

fn node_fixture() -> Fixture {
    let fixture = workflow_fixture();
    let node = node_root(&fixture);
    fs::create_dir_all(&node).unwrap();
    for name in [
        "package.json",
        "README.md",
        "loader.js",
        "install.js",
        "gigastt.d.ts",
    ] {
        fs::copy(
            repository_root().join("crates/gigastt-node").join(name),
            node.join(name),
        )
        .unwrap();
    }
    fs::write(node.join("gigastt.test.node"), b"native fixture").unwrap();
    fixture
}

fn node_root(fixture: &Fixture) -> PathBuf {
    fixture.root.join("crates/gigastt-node")
}

fn stage(fixture: &Fixture, step: &str) -> Output {
    run_workflow(
        &node_root(fixture),
        &workflow_step("node-prebuilds", step),
        &[("RUNNER_OS", "Linux"), ("TARGET", "test")],
    )
}

#[test]
fn test_actual_npm_pack_keeps_notices_and_excludes_native_fixture() {
    let fixture = node_fixture();
    let node = node_root(&fixture);
    assert_success(&stage(&fixture, "Stage Opura notices for publication"));
    assert_tar_notices(&node.join("opura-notices.tar.gz"), "");
    let result = Command::new("npm")
        .args(["pack", "--ignore-scripts", "--json"])
        .current_dir(&node)
        .output()
        .unwrap();
    assert_success(&result);
    let value: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
    let archive = node.join(value[0]["filename"].as_str().unwrap());
    assert_tar_notices(&archive, "package");
    let files = tar_files(&archive);
    assert!(
        !files
            .keys()
            .any(|path| path.to_string_lossy().ends_with(".node")
                || path.to_string_lossy().ends_with("opura-notices.tar.gz"))
    );
}

#[test]
fn test_prebuilt_upload_archive_keeps_notices() {
    let fixture = node_fixture();
    let node = node_root(&fixture);
    assert_success(&stage(&fixture, "Stage Opura notices for prebuilts"));
    assert_tar_notices(&node.join("opura-notices-test.tar.gz"), "");
    assert_eq!(
        fs::read(node.join("gigastt.test.node")).unwrap(),
        b"native fixture"
    );
    let workflow =
        fs::read_to_string(repository_root().join(".github/workflows/node-prebuilds.yml")).unwrap();
    assert!(workflow.contains("crates/gigastt-node/opura-notices.tar.gz"));
    assert!(
        workflow.contains("crates/gigastt-node/opura-notices-${{ matrix.settings.target }}.tar.gz")
    );
}

#[test]
fn test_node_older_sources_skip_notice_staging() {
    let fixture = node_fixture();
    fs::write(fixture.root.join("Cargo.lock"), "version = 4\n").unwrap();
    remove_notice_tools(&fixture.root);
    for step in [
        "Stage Opura notices for prebuilts",
        "Stage Opura notices for publication",
    ] {
        assert_success(&stage(&fixture, step));
    }
    assert!(
        !node_root(&fixture)
            .join("opura-notices-test.tar.gz")
            .exists()
    );
    assert!(!node_root(&fixture).join("opura-notices.tar.gz").exists());
}

#[test]
fn test_node_staging_rejects_invalid_sources_and_pins() {
    let fixture = node_fixture();
    for step in [
        "Stage Opura notices for prebuilts",
        "Stage Opura notices for publication",
    ] {
        let check = || stage(&fixture, step);
        invalid_source_checks(&fixture, check);
        invalid_pin_checks(&fixture, check);
    }
    assert!(
        !node_root(&fixture)
            .join("opura-notices-test.tar.gz")
            .exists()
    );
    assert!(!node_root(&fixture).join("opura-notices.tar.gz").exists());
}
