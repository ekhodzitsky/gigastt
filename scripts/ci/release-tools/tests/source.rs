//! Immutable tag selection, guarded release metadata, and Android identity tests.
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

struct Fixture {
    root: tempfile::TempDir,
    repo: PathBuf,
    checkout: PathBuf,
    release: String,
    dispatch: String,
}

impl Fixture {
    fn new() -> Self {
        let root = tempfile::tempdir().unwrap();
        let repo = root.path().join("source");
        fs::create_dir(&repo).unwrap();
        let checkout = root.path().join("checkout");
        let mut fixture = Self {
            root,
            repo,
            checkout,
            release: String::new(),
            dispatch: String::new(),
        };
        fixture.git(&["init", "-q"]);
        fixture.git(&["config", "user.email", "release-test@example.invalid"]);
        fixture.git(&["config", "user.name", "Release test"]);
        fixture.write_version("2.22.0", None);
        fixture.release = fixture.git(&["rev-parse", "HEAD"]);
        fixture.git(&["tag", "-a", "v2.22.0", "-m", "Release"]);
        fixture.write_version("2.23.0", None);
        fixture.dispatch = fixture.git(&["rev-parse", "HEAD"]);
        let result = Command::new("git")
            .args(["clone", "-q"])
            .arg(&fixture.repo)
            .arg(&fixture.checkout)
            .output()
            .unwrap();
        assert_success(&result);
        fixture
    }

    fn git(&self, args: &[&str]) -> String {
        let output = Command::new("git")
            .current_dir(&self.repo)
            .args(args)
            .output()
            .unwrap();
        assert_success(&output);
        String::from_utf8(output.stdout).unwrap().trim().to_owned()
    }

    fn write(&self, path: &str, content: impl AsRef<[u8]>) {
        let path = self.repo.join(path);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, content).unwrap();
    }

    fn commit(&self) {
        self.git(&["add", "."]);
        self.git(&["commit", "-qm", "Version fixture"]);
    }

    fn write_version(&self, version: &str, member: Option<&str>) {
        self.write(
            "Cargo.toml",
            format!(
                "[workspace]\nmembers=[\"crate\"]\n[workspace.package]\nversion=\"{version}\"\n"
            ),
        );
        let field = member.map_or_else(
            || "version.workspace=true".to_owned(),
            |v| format!("version=\"{v}\""),
        );
        self.write(
            "crate/Cargo.toml",
            format!("[package]\nname=\"example\"\n{field}\n"),
        );
        self.commit();
    }

    fn output(&self) -> PathBuf {
        self.root.path().join("outputs")
    }

    fn metadata(&self) -> PathBuf {
        self.root.path().join("metadata.json")
    }

    fn outputs(&self) -> BTreeMap<String, String> {
        fs::read_to_string(self.output())
            .unwrap()
            .lines()
            .map(|line| {
                let (key, value) = line.split_once('=').unwrap();
                (key.into(), value.into())
            })
            .collect()
    }

    fn release_command(&self, tag: &str) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_resolve-release"));
        command
            .current_dir(&self.checkout)
            .env("RELEASE_TAG", tag)
            .env("GITHUB_OUTPUT", self.output())
            .env("RELEASE_METADATA_PATH", self.metadata())
            .env("GITHUB_SERVER_URL", "https://github.com")
            .env("GITHUB_REPOSITORY", "example/repo")
            .env(
                "GITHUB_WORKFLOW_REF",
                "example/repo/.github/workflows/release.yml@refs/heads/main",
            )
            .env("GITHUB_REF", "refs/heads/main")
            .env("GITHUB_SHA", &self.dispatch)
            .env("GITHUB_RUN_ID", "123")
            .env("GITHUB_RUN_ATTEMPT", "2")
            .env("GITHUB_REPOSITORY_ID", "1234")
            .env("GITHUB_REPOSITORY_OWNER_ID", "5678")
            .env("RUNNER_ENVIRONMENT", "github-hosted")
            .env("GITHUB_EVENT_NAME", "workflow_dispatch")
            .env("COMBINED_V4", "false");
        command
    }

    fn release(&self, tag: &str, combined: bool) -> Output {
        self.release_command(tag)
            .env("COMBINED_V4", combined.to_string())
            .output()
            .unwrap()
    }

    fn android(&self, tag: &str, publish: bool, commit: &str) -> Output {
        Command::new(env!("CARGO_BIN_EXE_resolve-android"))
            .current_dir(&self.checkout)
            .env("RELEASE_TAG", tag)
            .env("ANDROID_PUBLISH", publish.to_string())
            .env("GITHUB_SHA", commit)
            .env("GITHUB_OUTPUT", self.output())
            .output()
            .unwrap()
    }

    fn combined_fixture(&self, report: Option<bool>) {
        self.write(
            "scripts/release_v4_models.py",
            "# Combined-aware tagged source fixture\n",
        );
        self.write("crates/gigastt/Cargo.toml", "[features]\nv4-mkl=[]\n");
        if let Some(complete) = report {
            write_receipt(self, complete);
        }
        self.commit();
        self.git(&["tag", "v2.23.0"]);
    }
}

fn write_receipt(fixture: &Fixture, complete: bool) {
    let report = json!({"schema":1,"status":"COMPLETE_FROZEN_MATRIX_REPORT",
        "matrix_sha256":"a".repeat(64), "private_report_sha256":"b".repeat(64),
        "planned_actual_requests":3, "valid_attempt_records":if complete {3} else {2},
        "successful_requests":2,"failed_requests":1,"technical_rows_with_issues":0,
        "precision_scope":"v4_fp32_only_legacy_int8_comparison"});
    let raw = serde_json::to_vec(&report).unwrap();
    fixture.write("models/v4-release-benchmark.json", &raw);
    let bundles = [
        "gigaam-v4-rnnt-fp32-cpu-v1",
        "gigaam-v4-ctc-fp32-cpu-v1",
        "gigaam-multilingual-v2-rnnt-fp32-cpu-file-v1",
        "gigaam-multilingual-v2-rnnt-fp32-cpu-native-v1",
        "gigaam-v4-vad-fp32-cpu-v1",
    ]
    .map(|id| json!({"id":id}));
    let manifest = json!({"schema":1, "application_tag":"v2.23.0",
        "benchmark":{"status":"complete","matrix_sha256":"a".repeat(64),
            "report_sha256":format!("{:x}",Sha256::digest(raw))}, "bundles":bundles});
    fixture.write(
        "models/v4-release-manifest.json",
        serde_json::to_vec(&manifest).unwrap(),
    );
}

fn assert_success(output: &Output) {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn assert_rejected(output: &Output, path: &Path) {
    assert!(!output.status.success());
    assert!(!path.exists());
}

#[test]
fn test_release_tag_and_provenance_immutable() {
    let fixture = Fixture::new();
    assert_success(&fixture.release("v2.22.0", false));
    let outputs = fixture.outputs();
    assert_eq!(outputs["commit"], fixture.release);
    assert_eq!(outputs["prerelease"], "false");
    let metadata: Value = serde_json::from_slice(&fs::read(fixture.metadata()).unwrap()).unwrap();
    assert_eq!(
        metadata,
        json!({"schema":1,"tag":"v2.22.0","commit":fixture.release,
        "repository":"example/repo","run_id":123,"run_attempt":2})
    );
    let predicate: Value = serde_json::from_str(&outputs["predicate"]).unwrap();
    let build = &predicate["buildDefinition"];
    assert_eq!(
        build["externalParameters"]["inputs"],
        json!({"tag":"v2.22.0"})
    );
    assert_eq!(
        build["internalParameters"]["github"],
        json!({"event_name":"workflow_dispatch",
        "repository_id":"1234","repository_owner_id":"5678","runner_environment":"github-hosted"})
    );
    assert_eq!(
        build["resolvedDependencies"][0]["digest"]["gitCommit"],
        fixture.dispatch
    );
    assert_eq!(
        build["resolvedDependencies"][1]["digest"]["gitCommit"],
        fixture.release
    );
    fixture.git(&["tag", "-f", "v2.22.0", &fixture.dispatch]);
    assert_ne!(fixture.git(&["rev-parse", "v2.22.0"]), outputs["commit"]);
}

#[test]
fn test_push_and_prerelease() {
    let fixture = Fixture::new();
    let result = fixture
        .release_command("v2.22.0")
        .env("GITHUB_REF", "refs/tags/v2.22.0")
        .env("GITHUB_SHA", &fixture.release)
        .env("GITHUB_EVENT_NAME", "push")
        .env(
            "GITHUB_WORKFLOW_REF",
            "example/repo/.github/workflows/release.yml@refs/tags/v2.22.0",
        )
        .output()
        .unwrap();
    assert_success(&result);
    let predicate: Value = serde_json::from_str(&fixture.outputs()["predicate"]).unwrap();
    assert!(
        predicate["buildDefinition"]["externalParameters"]
            .get("inputs")
            .is_none()
    );
    fixture.write_version("2.23.0-rc.1", None);
    fixture.git(&["tag", "v2.23.0-rc.1"]);
    fs::remove_file(fixture.output()).unwrap();
    assert_success(&fixture.release("v2.23.0-rc.1", false));
    assert_eq!(fixture.outputs()["prerelease"], "true");
}

#[test]
fn test_bad_tags_and_member_mismatch_leave_no_outputs() {
    let fixture = Fixture::new();
    for tag in [
        "v2.99.0",
        "main",
        "v02.22.0",
        "v2.22.0-01",
        "v2.22.0-rc..1",
        "v2.22.0+build",
        "v2.22.0\ninjected=yes",
    ] {
        assert_rejected(&fixture.release(tag, false), &fixture.output());
    }
    fixture.git(&["tag", "v2.24.0"]);
    assert_rejected(&fixture.release("v2.24.0", false), &fixture.output());
    fixture.write_version("2.24.1", Some("2.23.0"));
    fixture.git(&["tag", "v2.24.1"]);
    let mismatch = fixture.release("v2.24.1", false);
    assert_rejected(&mismatch, &fixture.output());
    assert!(String::from_utf8_lossy(&mismatch.stderr).contains("crate version"));
}

#[test]
fn test_combined_explicit_and_later_app_only() {
    let fixture = Fixture::new();
    fixture.combined_fixture(Some(true));
    assert_rejected(&fixture.release("v2.22.0", true), &fixture.output());
    assert_rejected(&fixture.release("v2.23.0", false), &fixture.output());
    assert_success(&fixture.release("v2.23.0", true));
    assert_eq!(fixture.outputs()["combined_v4"], "true");
    let metadata: Value = serde_json::from_slice(&fs::read(fixture.metadata()).unwrap()).unwrap();
    let raw = fs::read(fixture.repo.join("models/v4-release-manifest.json")).unwrap();
    assert_eq!(
        metadata["v4_manifest_sha256"],
        format!("{:x}", Sha256::digest(raw))
    );
    fixture.write_version("2.24.0", None);
    fixture.git(&["tag", "v2.24.0"]);
    fs::remove_file(fixture.output()).unwrap();
    assert_success(&fixture.release("v2.24.0", false));
    assert_eq!(fixture.outputs()["combined_v4"], "false");
    assert_eq!(fixture.outputs()["v4_enabled"], "true");
    fs::remove_file(fixture.output()).unwrap();
    assert_rejected(&fixture.release("v2.24.0", true), &fixture.output());
}

#[test]
fn test_missing_incomplete_duplicate_receipt_fails_closed() {
    for report in [None, Some(false)] {
        let fixture = Fixture::new();
        fixture.combined_fixture(report);
        assert_rejected(&fixture.release("v2.23.0", true), &fixture.output());
    }
    let fixture = Fixture::new();
    fixture.combined_fixture(Some(true));
    let path = fixture.repo.join("models/v4-release-manifest.json");
    let original = fs::read_to_string(&path).unwrap();
    fs::write(path, original.replacen('{', "{\"schema\":1,", 1)).unwrap();
    fixture.commit();
    fixture.git(&["tag", "-f", "v2.23.0"]);
    assert_rejected(&fixture.release("v2.23.0", true), &fixture.output());
}

#[test]
fn test_first_combined_tag_cannot_use_unsupported_source() {
    let fixture = Fixture::new();
    fixture.git(&["tag", "v2.23.0"]);
    assert_rejected(&fixture.release("v2.23.0", false), &fixture.output());
}

#[test]
fn test_android_tag_or_dispatch() {
    let fixture = Fixture::new();
    assert_success(&fixture.android("v2.22.0", true, &fixture.dispatch));
    assert_eq!(fixture.outputs()["commit"], fixture.release);
    fs::remove_file(fixture.output()).unwrap();
    assert_success(&fixture.android("", false, &fixture.dispatch));
    assert_eq!(fixture.outputs()["commit"], fixture.dispatch);
    assert_eq!(fixture.outputs()["tag"], "");
    fs::remove_file(fixture.output()).unwrap();
    assert_rejected(
        &fixture.android("", true, &fixture.dispatch),
        &fixture.output(),
    );
    assert_rejected(&fixture.android("", false, "HEAD"), &fixture.output());
    for tag in ["main", "v2.99.0", "v2.22.0\nversion=evil"] {
        assert_rejected(
            &fixture.android(tag, true, &fixture.dispatch),
            &fixture.output(),
        );
    }
}

#[test]
fn test_future_ordinary_release_does_not_require_new_receipt() {
    let fixture = Fixture::new();
    fixture.combined_fixture(None);
    fixture.write_version("2.24.1", None);
    fixture.git(&["tag", "v2.24.1"]);
    assert_success(&fixture.release("v2.24.1", false));
    assert_eq!(fixture.outputs()["v4_enabled"], "true");
    assert_eq!(fixture.outputs()["combined_v4"], "false");
}

#[test]
fn test_workflow_still_uses_validated_source_outputs() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let release = fs::read_to_string(root.join(".github/workflows/release.yml")).unwrap();
    assert!(release.contains("prerelease: ${{ steps.source.outputs.prerelease }}"));
    assert!(release.contains("prerelease: ${{ needs.resolve-release.outputs.prerelease }}"));
    let android = fs::read_to_string(root.join(".github/workflows/android-aar.yml")).unwrap();
    assert!(android.contains("ref: ${{ needs.resolve.outputs.commit }}"));
    assert!(android.contains("ANDROID_VERSION: ${{ needs.resolve.outputs.version }}"));
    assert!(
        android.contains("gradle :gigastt:assembleRelease -PVERSION_NAME=\"$ANDROID_VERSION\"")
    );
    assert!(android.contains("gradle :gigastt:publish -PVERSION_NAME=\"$ANDROID_VERSION\""));
    assert!(android.contains("gh release view \"$RELEASE_TAG\""));
    assert!(android.contains("gh release upload \"$RELEASE_TAG\""));
    assert!(!android.contains("softprops/action-gh-release"));
}

#[path = "source/native_marker.rs"]
mod native_marker;
