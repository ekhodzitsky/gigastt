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

struct Options {
    target: &'static str,
    coreml: bool,
    portable: bool,
    tool_status: i32,
    archive: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            target: "macos",
            coreml: true,
            portable: false,
            tool_status: 0,
            archive: true,
        }
    }
}

fn invoke(script: &BuildScript, options: Options) -> (Output, PathBuf) {
    let fixture = tempfile::Builder::new()
        .prefix("coreml build ")
        .tempdir()
        .unwrap();
    let root = fixture.path();
    let resource = root.join("Xcode Toolchain/lib/clang/19");
    let directory = resource.join("lib/darwin");
    fs::create_dir_all(&directory).unwrap();
    if options.archive {
        fs::write(directory.join("libclang_rt.osx.a"), b"test archive").unwrap();
    }
    executable(
        &root.join("xcrun"),
        &format!(
            "#!/bin/sh\ntest \"$*\" = \"--sdk macosx clang --print-resource-dir\" || exit 99\nprintf \"%s\\n\" \"{}\"\nexit {}\n",
            resource.display(),
            options.tool_status,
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
        .env("CARGO_CFG_TARGET_OS", options.target);
    if options.coreml {
        command.env("CARGO_FEATURE_COREML", "1");
    }
    if options.portable {
        command.env("CARGO_FEATURE_V4_PORTABLE", "1");
    }
    (command.output().unwrap(), directory)
}

#[test]
fn test_macos_coreml_links_selected_toolchain_runtime() {
    let script = BuildScript::compile();
    let (result, directory) = invoke(&script, Options::default());
    assert_status(&result, 0, "macOS CoreML");
    let output = String::from_utf8(result.stdout).unwrap();
    has(
        &output,
        &format!("cargo:rustc-link-search=native={}\n", directory.display()),
    );
    has(&output, "cargo:rustc-link-lib=static=clang_rt.osx\n");
}

#[test]
fn test_macos_portable_links_runtime_without_coreml_feature() {
    let script = BuildScript::compile();
    let (result, _) = invoke(
        &script,
        Options {
            coreml: false,
            portable: true,
            ..Options::default()
        },
    );
    assert_status(&result, 0, "macOS portable");
    has(
        &String::from_utf8(result.stdout).unwrap(),
        "cargo:rustc-link-lib=static=clang_rt.osx\n",
    );
}

#[test]
fn test_other_targets_and_cpu_only_do_not_require_xcode() {
    let script = BuildScript::compile();
    for (target, coreml, portable) in [
        ("linux", true, false),
        ("ios", true, false),
        ("linux", false, true),
        ("ios", false, true),
        ("macos", false, false),
    ] {
        let (result, _) = invoke(
            &script,
            Options {
                target,
                coreml,
                portable,
                tool_status: 42,
                ..Options::default()
            },
        );
        assert_status(&result, 0, target);
        lacks(&String::from_utf8(result.stdout).unwrap(), "rustc-link-");
    }
}

#[test]
fn test_failed_tool_is_not_silently_ignored() {
    let script = BuildScript::compile();
    let (result, _) = invoke(
        &script,
        Options {
            tool_status: 42,
            ..Options::default()
        },
    );
    assert!(!result.status.success());
    lacks(&String::from_utf8(result.stdout).unwrap(), "rustc-link-lib");
}

#[test]
fn test_missing_archive_is_not_silently_ignored() {
    let script = BuildScript::compile();
    let (result, _) = invoke(
        &script,
        Options {
            archive: false,
            ..Options::default()
        },
    );
    assert!(!result.status.success());
    lacks(&String::from_utf8(result.stdout).unwrap(), "rustc-link-lib");
}
