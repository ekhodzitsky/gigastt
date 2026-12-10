use super::*;

fn package(fixture: &Fixture, runner: &str) -> Output {
    let target = fixture.root.join("target/test/release");
    fs::create_dir_all(&target).unwrap();
    let executable = if runner == "Windows" {
        "gigastt.exe"
    } else {
        "gigastt"
    };
    fs::write(target.join(executable), b"fixture executable").unwrap();
    let output = fixture.root.join("output");
    run_workflow(
        &fixture.root,
        &workflow_step("release", "Package tarball"),
        &[
            ("TARGET", "test"),
            ("TAG", "v0"),
            ("SUFFIX", "test"),
            ("RUNNER_OS", runner),
            ("V4_ENABLED", "false"),
            ("GITHUB_OUTPUT", output.to_str().unwrap()),
            ("TMPDIR", fixture.root.to_str().unwrap()),
        ],
    )
}

fn package_ffi(fixture: &Fixture) -> Output {
    let target = fixture.root.join("target/test/release");
    let include = fixture.root.join("crates/gigastt-ffi/include");
    fs::create_dir_all(&target).unwrap();
    fs::create_dir_all(&include).unwrap();
    for name in ["libgigastt_ffi.so", "libgigastt_ffi.a"] {
        fs::write(target.join(name), name).unwrap();
    }
    fs::write(include.join("gigastt.h"), "gigastt.h").unwrap();
    let output = fixture.root.join("output");
    run_workflow(
        &fixture.root,
        &workflow_step("release", "Package FFI tarball"),
        &[
            ("TARGET", "test"),
            ("TAG", "v0"),
            ("SUFFIX", "test"),
            ("GITHUB_OUTPUT", output.to_str().unwrap()),
            ("TMPDIR", fixture.root.to_str().unwrap()),
        ],
    )
}

fn deb_preflight(fixture: &Fixture) -> Output {
    let step = workflow_step("release", "Build deb packages");
    let step = step.split("cargo deb --no-build").next().unwrap();
    run_workflow(
        &fixture.root,
        step,
        &[
            ("TARGET", "test"),
            ("TAG", "v0"),
            ("TMPDIR", fixture.root.to_str().unwrap()),
        ],
    )
}

#[test]
fn test_native_archive_notices_on_all_target_platforms() {
    let fixture = workflow_fixture();
    for runner in ["Linux", "macOS", "Windows"] {
        assert_success(&package(&fixture, runner));
        assert_tar_notices(&fixture.root.join("gigastt-0-test.tar.gz"), "");
    }
}

#[test]
fn test_ffi_archive_notices_and_libraries() {
    let fixture = workflow_fixture();
    assert_success(&package_ffi(&fixture));
    let archive = fixture.root.join("gigastt-ffi-0-test.tar.gz");
    assert_tar_notices(&archive, "");
    let files = tar_files(&archive);
    for name in [
        "lib/libgigastt_ffi.so",
        "lib/libgigastt_ffi.a",
        "include/gigastt.h",
    ] {
        assert_eq!(
            files[Path::new(name)],
            Path::new(name)
                .file_name()
                .unwrap()
                .to_str()
                .unwrap()
                .as_bytes()
        );
    }
}

#[test]
fn test_older_source_checkouts_without_opura_do_not_stage_notices() {
    let fixture = workflow_fixture();
    fs::write(fixture.root.join("Cargo.lock"), "version = 4\n").unwrap();
    remove_notice_tools(&fixture.root);
    assert_success(&package(&fixture, "Linux"));
    assert_success(&package_ffi(&fixture));
    assert_success(&deb_preflight(&fixture));
    for archive in ["gigastt-0-test.tar.gz", "gigastt-ffi-0-test.tar.gz"] {
        assert!(
            !tar_files(&fixture.root.join(archive))
                .keys()
                .any(|name| name.to_string_lossy().contains("opura"))
        );
    }
}

#[test]
fn test_opura_only_historical_source_archive() {
    let fixture = workflow_fixture();
    let lock = fixture.root.join("Cargo.lock");
    let original = fs::read_to_string(&lock).unwrap();
    let filtered = original
        .split("[[package]]")
        .filter(|entry| !entry.contains("name = \"syom\"") && !entry.contains("name = \"unlace\""))
        .collect::<Vec<_>>()
        .join("[[package]]");
    fs::write(lock, filtered).unwrap();
    for folder in ["syom-0.10.3", "unlace-0.2.5"] {
        fs::remove_dir_all(fixture.source(&format!("notices/{folder}"))).unwrap();
    }
    assert_success(&package(&fixture, "Linux"));
    let files = tar_files(&fixture.root.join("gigastt-0-test.tar.gz"));
    for (name, expected) in PAYLOAD {
        if name.starts_with("notices/opura") {
            assert_eq!(original_digest(&files[Path::new(name)]), expected);
        } else {
            assert!(!files.contains_key(Path::new(name)));
        }
    }
}

#[test]
fn test_native_archive_rejects_invalid_sources_and_pins() {
    let fixture = workflow_fixture();
    let check = || package(&fixture, "Linux");
    invalid_source_checks(&fixture, check);
    invalid_pin_checks(&fixture, check);
    assert!(!fixture.root.join("gigastt-0-test.tar.gz").exists());
}

#[test]
fn test_ffi_archive_rejects_invalid_sources_and_pins() {
    let fixture = workflow_fixture();
    let check = || package_ffi(&fixture);
    invalid_source_checks(&fixture, check);
    invalid_pin_checks(&fixture, check);
    assert!(!fixture.root.join("gigastt-ffi-0-test.tar.gz").exists());
}

#[test]
fn test_deb_preflight_rejects_invalid_sources_and_pins() {
    let fixture = workflow_fixture();
    assert_success(&deb_preflight(&fixture));
    let check = || deb_preflight(&fixture);
    invalid_source_checks(&fixture, check);
    invalid_pin_checks(&fixture, check);
}

#[test]
fn test_deb_notice_assets() {
    let root = repository_root();
    let manifest = root.join("crates/gigastt/Cargo.toml");
    let manifest_text: toml::Value =
        toml::from_str(&fs::read_to_string(&manifest).unwrap()).unwrap();
    let assets = manifest_text["package"]["metadata"]["deb"]["assets"]
        .as_array()
        .unwrap();
    for (name, digest) in PAYLOAD {
        let destination = format!("usr/share/doc/gigastt/{name}");
        let matches: Vec<_> = assets
            .iter()
            .filter_map(toml::Value::as_array)
            .filter(|entry| entry.get(1).and_then(toml::Value::as_str) == Some(&destination))
            .collect();
        assert_eq!(matches.len(), 1);
        let fields: Vec<_> = matches[0]
            .iter()
            .map(|field| field.as_str().unwrap())
            .collect();
        let expected = format!("../../packaging/{name}");
        assert_eq!(fields, [expected.as_str(), destination.as_str(), "644"]);
        assert_eq!(
            original_digest(&fs::read(manifest.parent().unwrap().join(&expected)).unwrap()),
            digest
        );
    }
}

#[test]
#[cfg(unix)]
fn test_offline_bundle_and_installer_preserve_complete_notices() {
    use common::assert_notices;
    let fixture = workflow_fixture();
    let bundle = offline_bundle(&fixture);
    let unpacked = fixture.root.join("unpacked");
    tar::Archive::new(GzDecoder::new(File::open(bundle).unwrap()))
        .unpack(&unpacked)
        .unwrap();
    assert_notices(&unpacked);
    let prefix = fixture.root.join("prefix");
    let tools = fixture.root.join("tools");
    stub_identity(&tools);
    for (name, _) in PAYLOAD {
        let path = unpacked.join(name);
        let original = fs::read(&path).unwrap();
        fs::write(&path, b"damaged").unwrap();
        assert!(!install(&unpacked, &prefix, &tools).status.success());
        assert!(!prefix.exists());
        fs::remove_file(&path).unwrap();
        assert!(!install(&unpacked, &prefix, &tools).status.success());
        assert!(!prefix.exists());
        fs::write(path, original).unwrap();
    }
    assert_success(&install(&unpacked, &prefix, &tools));
    assert_notices(&prefix.join("share/doc/gigastt"));
}

#[cfg(unix)]
fn offline_bundle(fixture: &Fixture) -> PathBuf {
    let models = fixture.root.join("models");
    fs::create_dir_all(models.join("punct")).unwrap();
    for name in [
        "v3_rnnt_encoder_int8.onnx",
        "v3_rnnt_decoder.onnx",
        "v3_rnnt_joint.onnx",
        "v3_vocab.txt",
        "punct/rupunct_small_int8.onnx",
        "punct/tokenizer.json",
        "punct/config.json",
    ] {
        fs::write(models.join(name), b"fixture").unwrap();
    }
    let result = shell(&fixture.root)
        .arg(
            fixture
                .root
                .join("scripts/packaging/build_offline_bundle.sh"),
        )
        .args(["--version", "0", "--suffix", "test", "--binary"])
        .arg(fixture.root.join("LICENSE"))
        .arg("--models")
        .arg(models)
        .arg("--output")
        .arg(&fixture.root)
        .output()
        .unwrap();
    assert_success(&result);
    fixture.root.join("gigastt-0-offline-test.tar.gz")
}

#[cfg(unix)]
fn stub_identity(tools: &Path) {
    use std::os::unix::fs::PermissionsExt;
    fs::create_dir(tools).unwrap();
    let id = tools.join("id");
    fs::write(&id, "#!/bin/sh\n[ \"$1\" = -u ] && echo 0\n").unwrap();
    fs::set_permissions(id, fs::Permissions::from_mode(0o755)).unwrap();
}

#[cfg(unix)]
fn install(unpacked: &Path, prefix: &Path, tools: &Path) -> Output {
    let mut paths = vec![tools.to_path_buf()];
    paths.extend(std::env::split_paths(&std::env::var_os("PATH").unwrap()));
    shell(unpacked)
        .env("PATH", std::env::join_paths(paths).unwrap())
        .arg(unpacked.join("install.sh"))
        .args(["--no-systemd", "--prefix"])
        .arg(prefix)
        .arg("--model-root")
        .arg(prefix.join("models"))
        .output()
        .unwrap()
}

#[test]
fn test_tagged_source_uses_legacy_notice_script_only_when_rust_tool_is_absent() {
    let fixture = workflow_fixture();
    let legacy = fixture.root.join("scripts/stage-opura-notices.py");
    fs::write(&legacy, "raise SystemExit('fixture legacy notice tool')\n").unwrap();
    assert_success(&package(&fixture, "Linux"));
    fs::remove_dir_all(fixture.root.join("scripts/packaging/notice-tools")).unwrap();
    for result in [
        package(&fixture, "Linux"),
        package_ffi(&fixture),
        deb_preflight(&fixture),
    ] {
        assert!(!result.status.success());
        assert!(String::from_utf8_lossy(&result.stderr).contains("fixture legacy notice tool"));
    }
    fs::remove_file(legacy).unwrap();
    for result in [
        package(&fixture, "Linux"),
        package_ffi(&fixture),
        deb_preflight(&fixture),
    ] {
        assert!(!result.status.success());
        assert!(String::from_utf8_lossy(&result.stdout).contains("Missing decoder notice tool"));
    }
}
