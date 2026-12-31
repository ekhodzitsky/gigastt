//! Validate Apple compiler runtime discovery with a mocked xcrun.
use gigastt_ci_tests::support;
use std::{
    env, fs,
    path::PathBuf,
    process::{Command, Output},
};
use support::{assert_status, executable, has, lacks, mock_path, root};
use tempfile::TempDir;

struct BuildScript {
    directory: TempDir,
}

impl BuildScript {
    fn compile() -> Self {
        let directory = tempfile::tempdir().unwrap();
        let binary = directory.path().join("build-script");
        let result = Command::new("rustc")
            .arg("--edition=2024")
            .arg(root().join("crates/gigastt-core/build.rs"))
            .arg("-o")
            .arg(binary)
            .output()
            .unwrap();
        assert_status(&result, 0, "compile build script");
        Self { directory }
    }

    fn path(&self) -> PathBuf {
        self.directory.path().join("build-script")
    }
}

const COREML: Option<&str> = Some("CARGO_FEATURE_COREML");
const ANE: Option<&str> = Some("CARGO_FEATURE_ANE");
const PORTABLE: Option<&str> = Some("CARGO_FEATURE_V4_PORTABLE");

enum Xcode {
    Available,
    MissingArchive,
    ToolError,
}

fn invoke(
    script: &BuildScript,
    target: &str,
    feature: Option<&str>,
    xcode: Xcode,
) -> (Output, PathBuf) {
    let fixture = tempfile::Builder::new()
        .prefix("coreml build ")
        .tempdir()
        .unwrap();
    let root = fixture.path();
    let resource = root.join("Xcode Toolchain/lib/clang/19");
    let directory = resource.join("lib/darwin");
    fs::create_dir_all(&directory).unwrap();
    if !matches!(xcode, Xcode::MissingArchive) {
        fs::write(directory.join("libclang_rt.osx.a"), b"test archive").unwrap();
    }
    let fails = matches!(xcode, Xcode::ToolError);
    executable(
        &root.join("xcrun"),
        &format!(
            "#!/bin/sh\ntest \"$*\" = \"--sdk macosx clang --print-resource-dir\" || exit 99\nprintf \"%s\\n\" \"{}\"\nexit {}\n",
            resource.display(),
            if fails { 42 } else { 0 },
        ),
    );
    let mut command = Command::new(script.path());
    for (key, _) in env::vars_os() {
        if key.to_string_lossy().starts_with("CARGO_") {
            command.env_remove(key);
        }
    }
    command
        .env("PATH", mock_path(root))
        .env("CARGO_CFG_TARGET_OS", target);
    if let Some(feature) = feature {
        command.env(feature, "1");
    }
    (command.output().unwrap(), directory)
}

#[test]
fn test_macos_coreml_links_selected_toolchain_runtime() {
    let script = BuildScript::compile();
    for feature in [COREML, ANE] {
        let (result, directory) = invoke(&script, "macos", feature, Xcode::Available);
        assert_status(&result, 0, "macOS CoreML or ANE");
        let output = String::from_utf8(result.stdout).unwrap();
        has(
            &output,
            &format!("cargo:rustc-link-search=native={}\n", directory.display()),
        );
        has(&output, "cargo:rustc-link-lib=static=clang_rt.osx\n");
    }
}

#[test]
fn test_macos_portable_links_runtime_without_coreml_feature() {
    let script = BuildScript::compile();
    let (result, _) = invoke(&script, "macos", PORTABLE, Xcode::Available);
    assert_status(&result, 0, "macOS portable");
    has(
        &String::from_utf8(result.stdout).unwrap(),
        "cargo:rustc-link-lib=static=clang_rt.osx\n",
    );
}

#[test]
fn test_other_targets_and_cpu_only_do_not_require_xcode() {
    let script = BuildScript::compile();
    for (target, feature) in [
        ("linux", COREML),
        ("ios", COREML),
        ("linux", ANE),
        ("ios", ANE),
        ("linux", PORTABLE),
        ("ios", PORTABLE),
        ("macos", None),
    ] {
        let (result, _) = invoke(&script, target, feature, Xcode::ToolError);
        assert_status(&result, 0, target);
        lacks(&String::from_utf8(result.stdout).unwrap(), "rustc-link-");
    }
}

#[test]
fn test_failed_tool_is_not_silently_ignored() {
    let script = BuildScript::compile();
    let (result, _) = invoke(&script, "macos", COREML, Xcode::ToolError);
    assert!(!result.status.success());
    lacks(&String::from_utf8(result.stdout).unwrap(), "rustc-link-lib");
}

#[test]
fn test_missing_archive_is_not_silently_ignored() {
    let script = BuildScript::compile();
    let (result, _) = invoke(&script, "macos", COREML, Xcode::MissingArchive);
    assert!(!result.status.success());
    lacks(&String::from_utf8(result.stdout).unwrap(), "rustc-link-lib");
}
