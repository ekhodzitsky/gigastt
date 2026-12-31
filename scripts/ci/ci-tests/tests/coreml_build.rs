//! Validate target-dependent build flags and Apple linker discovery with a mocked xcrun.
use gigastt_ci_tests::support;
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};
use support::{assert_status, executable, has, lacks, mock_path, root};
use tempfile::TempDir;

fn compile(package: &str) -> (TempDir, PathBuf) {
    let directory = tempfile::tempdir().unwrap();
    let binary = directory.path().join("build-script");
    let result = Command::new("rustc")
        .arg("--edition=2024")
        .arg(root().join("crates").join(package).join("build.rs"))
        .arg("-o")
        .arg(&binary)
        .output()
        .unwrap();
    assert_status(&result, 0, package);
    (directory, binary)
}

const COREML: Option<&str> = Some("CARGO_FEATURE_COREML");
const ANE: Option<&str> = Some("CARGO_FEATURE_ANE");
const PORTABLE: &str = "CARGO_FEATURE_V4_PORTABLE";

enum Xcode {
    Available,
    MissingArchive,
    ToolError,
}

fn invoke(script: &Path, target: &str, feature: Option<&str>, xcode: Xcode) -> (Output, PathBuf) {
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
    let mut command = Command::new(script);
    command
        .env_clear()
        .env("PATH", mock_path(root))
        .env("CARGO_CFG_TARGET_OS", target);
    if let Some(feature) = feature {
        command.env(feature, "1");
    }
    (command.output().unwrap(), directory)
}

#[test]
fn test_macos_coreml_links_selected_toolchain_runtime() {
    let (_dir, script) = compile("gigastt-core");
    for feature in [COREML, ANE, Some(PORTABLE)] {
        let (result, directory) = invoke(&script, "macos", feature, Xcode::Available);
        assert_status(&result, 0, "macOS compiler runtime");
        let output = String::from_utf8(result.stdout).unwrap();
        has(
            &output,
            &format!("cargo:rustc-link-search=native={}\n", directory.display()),
        );
        has(&output, "cargo:rustc-link-lib=static=clang_rt.osx\n");
    }
}

#[test]
fn test_other_targets_and_cpu_only_do_not_require_xcode() {
    let (_dir, script) = compile("gigastt-core");
    for (target, feature) in [
        ("linux", COREML),
        ("ios", COREML),
        ("linux", ANE),
        ("ios", ANE),
        ("linux", Some(PORTABLE)),
        ("ios", Some(PORTABLE)),
        ("macos", None),
    ] {
        let (result, _) = invoke(&script, target, feature, Xcode::ToolError);
        assert_status(&result, 0, target);
        lacks(&String::from_utf8(result.stdout).unwrap(), "rustc-link-");
    }
}

#[test]
fn test_compiler_runtime_discovery_fails_closed() {
    let (_dir, script) = compile("gigastt-core");
    for failure in [Xcode::ToolError, Xcode::MissingArchive] {
        let (result, _) = invoke(&script, "macos", COREML, failure);
        assert!(!result.status.success());
        lacks(&String::from_utf8(result.stdout).unwrap(), "rustc-link-lib");
    }
}

#[test]
fn test_v4_target_and_frontend_matrix() {
    for package in ["gigastt-core", "gigastt"] {
        let (_dir, script) = compile(package);
        for (os, arch, abi, mkl_target) in [
            ("linux", "x86_64", "gnu", true),
            ("linux", "x86_64", "musl", false),
            ("linux", "aarch64", "gnu", false),
            ("windows", "x86_64", "gnu", false),
        ] {
            for (portable, mkl) in [(false, false), (false, true), (true, false), (true, true)] {
                let mut cmd = Command::new(&script);
                cmd.env_clear()
                    .env("CARGO_CFG_TARGET_OS", os)
                    .env("CARGO_CFG_TARGET_ARCH", arch)
                    .env("CARGO_CFG_TARGET_ENV", abi);
                if portable {
                    cmd.env(PORTABLE, "1");
                }
                if mkl {
                    cmd.env("CARGO_FEATURE_V4_MKL", "1");
                }
                let result = cmd.output().unwrap();
                assert_status(&result, 0, package);
                let output = String::from_utf8(result.stdout).unwrap();
                let enabled = |name| output.contains(&format!("cargo:rustc-cfg={name}\n"));
                let case = format!("{package} {os}/{arch}/{abi} portable={portable} mkl={mkl}");
                let available = portable || (mkl && mkl_target);
                assert_eq!(enabled("v4_inference"), available, "{case}");
                let ort = package == "gigastt-core" && available;
                assert_eq!(enabled("v4_ort"), ort, "{case}");
                assert_eq!(enabled("v4_mkl_runtime"), ort && mkl_target, "{case}");
            }
        }
    }
}
