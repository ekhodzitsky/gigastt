//! Qualification mode must build the reviewed Apple artifact without publishing.
use crate::support::{
    assert_status, block, dedent, has, has_all, named_step, read, regex, root, workflow,
};
use std::process::Command;

#[test]
fn test_dispatch_mode_and_source_guard() {
    let ios = workflow("ios-xcframework");
    let option = block(&ios, r"(?m)^      qualification_only:\n((?:        .*\n)+)");
    has_all(option, &["default: false", "type: boolean"]);
    let tag = block(&ios, r"(?m)^      tag:\n((?:        .*\n)+)");
    has(tag, "required: false");
    let step = named_step(&ios, "Validate dispatch source and mode");
    let guard = dedent(step.split_once("        run: |\n").unwrap().1);
    let head = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .current_dir(root())
        .output()
        .unwrap();
    assert!(head.status.success());
    let head = String::from_utf8(head.stdout).unwrap();
    let head = head.trim();
    let wrong = "0".repeat(40);
    for (qualification, release_tag, sha, expected) in [
        ("true", "", head, 0),
        ("false", "v2.23.0", head, 0),
        ("false", "", head, 1),
        ("true", "v2.23.0", head, 1),
        ("true", "", wrong.as_str(), 1),
        ("unknown", "", head, 1),
    ] {
        let result = Command::new("bash")
            .args(["-eo", "pipefail", "-c", &guard])
            .current_dir(root())
            .env("QUALIFICATION_ONLY", qualification)
            .env("RELEASE_TAG", release_tag)
            .env("GITHUB_SHA", sha)
            .output()
            .unwrap();
        assert_status(
            &result,
            expected,
            &format!("{qualification}, {release_tag}, {sha}"),
        );
    }
}

#[test]
fn test_apple_build_and_package_deployment_targets_match() {
    let ios = workflow("ios-xcframework");
    assert!(regex(r"(?m)^  IPHONEOS_DEPLOYMENT_TARGET: '15\.1'$").is_match(&ios));
    assert!(regex(r"(?m)^  MACOSX_DEPLOYMENT_TARGET: '13\.4'$").is_match(&ios));
    has_all(
        &ios,
        &[
            "platforms: [.macOS(\"13.4\")]",
            "platforms: [.iOS(\"15.1\")]",
        ],
    );
    let package = read("packaging/swift/Package.swift");
    has_all(&package, &[".iOS(\"15.1\")", ".macOS(\"13.4\")"]);
}

#[test]
fn test_xcframework_builds_and_links_the_shipped_archive() {
    let ios = workflow("ios-xcframework");
    for target in [
        "aarch64-apple-ios",
        "aarch64-apple-ios-sim",
        "x86_64-apple-ios",
        "aarch64-apple-darwin",
    ] {
        has(
            &ios,
            &format!(
                "cargo rustc --release -p gigastt-ffi --target {target} --crate-type staticlib"
            ),
        );
    }
    let smoke = named_step(&ios, "Link iOS arm64 archive consumers");
    has_all(
        smoke,
        &[
            "gigastt_engine_new(",
            "gigastt_engine_free(",
            "-Wl,-undefined,error",
            // All args after -verify_arch are architecture names, so input precedes it.
            "xcrun lipo \"$output\" -verify_arch arm64",
            "arm64-apple-ios\"$IPHONEOS_DEPLOYMENT_TARGET\"",
            "arm64-apple-ios\"${IPHONEOS_DEPLOYMENT_TARGET}\"-simulator",
            "-lc++ -liconv -framework Foundation -framework CoreML",
        ],
    );
    let links = [
        ".linkedLibrary(\"c++\")",
        ".linkedLibrary(\"iconv\")",
        ".linkedFramework(\"Foundation\")",
        ".linkedFramework(\"CoreML\")",
    ];
    has_all(&read("packaging/swift/Package.swift"), &links);
    has_all(&ios, &links);
}

#[test]
fn test_qualification_cannot_enter_publication_steps() {
    let ios = workflow("ios-xcframework");
    for name in [
        "Resolve publication credentials",
        "Validate SWIFT_PACKAGE_TOKEN",
        "Sign zip with minisign",
        "Warn on missing minisign secret",
        "Attach to release",
        "Update Package.swift url/checksum",
        "Commit + push Package.swift",
        "Mirror package to gigastt-swift",
        "Warn on missing SWIFT_PACKAGE_TOKEN",
        "Job summary",
    ] {
        let condition = block(named_step(&ios, name), r"(?m)^        if: (.*)$");
        assert!(
            condition.starts_with("inputs.tag != '' && !inputs.qualification_only"),
            "{name}: {condition}"
        );
    }
    assert!(
        regex(r"(?m)^  verify-spm:\n    if: inputs.tag != '' && !inputs.qualification_only$")
            .is_match(&ios)
    );
    has_all(
        &ios,
        &[
            "persist-credentials: ${{ !inputs.qualification_only }}",
            "save-if: ${{ github.ref == 'refs/heads/main' && !inputs.qualification_only }}",
        ],
    );
}

#[test]
fn test_qualification_uploads_source_artifact() {
    let ios = workflow("ios-xcframework");
    let upload = named_step(&ios, "Upload source qualification artifact");
    has_all(
        upload,
        &[
            "if: inputs.qualification_only && inputs.tag == ''",
            "uses: actions/upload-artifact@v4",
            "if-no-files-found: error",
        ],
    );
}
