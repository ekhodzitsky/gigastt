//! Local-only release control contracts.
use gigastt_release_tools::{baseline, homebrew, statuses, version_tag};
use serde_json::json;
use std::path::Path;
use std::process::{Command, Output};

fn git(repository: &Path, args: &[&str]) -> String {
    let output = Command::new("git")
        .current_dir(repository)
        .args(args)
        .output()
        .unwrap();
    assert_success(&output);
    String::from_utf8(output.stdout).unwrap().trim().to_owned()
}

fn assert_success(output: &Output) {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn test_exact_baseline_only() {
    let directory = tempfile::tempdir().unwrap();
    let repo = directory.path();
    git(repo, &["init", "-q"]);
    git(repo, &["config", "user.email", "test@example.invalid"]);
    git(repo, &["config", "user.name", "Test"]);
    git(repo, &["commit", "--allow-empty", "-qm", "base"]);
    let base = git(repo, &["rev-parse", "HEAD"]);
    git(repo, &["commit", "--allow-empty", "-qm", "candidate"]);
    let head = git(repo, &["rev-parse", "HEAD"]);
    assert_eq!(baseline::resolve(&base, repo).unwrap(), base);
    git(repo, &["checkout", "-q", "--detach", &base]);
    git(repo, &["commit", "--allow-empty", "-qm", "other"]);
    let other = git(repo, &["rev-parse", "HEAD"]);
    git(repo, &["checkout", "-q", "--detach", &head]);
    for revision in ["", "HEAD^", "--help", &"a".repeat(40), &head, &other] {
        assert!(baseline::resolve(revision, repo).is_err(), "{revision}");
    }
}

#[test]
fn test_tag_validation() {
    for valid in ["v2.22.0", "v2.22.0-rc.1"] {
        assert_eq!(version_tag(valid).unwrap(), &valid[1..]);
    }
    for invalid in [
        "main",
        "v02.22.0",
        "v2.22.0/invalid",
        "v2.22.0\ninvalid",
        "v2.22.0-rc..1",
        "v2.22.0-01",
        "v2.22.0+build",
    ] {
        assert!(version_tag(invalid).is_err(), "{invalid}");
    }
}

#[test]
fn test_homebrew_resolver_preserves_existing_output() {
    let directory = tempfile::tempdir().unwrap();
    let output = directory.path().join("output");
    std::fs::write(&output, "existing=1\n").unwrap();
    let run = |tag| {
        Command::new(env!("CARGO_BIN_EXE_resolve-homebrew-release"))
            .args(["--tag", tag, "--output", output.to_str().unwrap()])
            .output()
            .unwrap()
    };
    assert!(!run("main").status.success());
    assert_eq!(std::fs::read_to_string(&output).unwrap(), "existing=1\n");
    assert_success(&run("v2.22.0"));
    assert_success(&run("v2.22.0-rc.1"));
    assert_eq!(
        std::fs::read_to_string(output).unwrap(),
        "existing=1\ntag=v2.22.0\ntag=v2.22.0-rc.1\n"
    );
}

fn checksums() -> String {
    homebrew::TARGETS
        .iter()
        .enumerate()
        .map(|(i, target)| {
            format!(
                "{}  gigastt-2.22.0-{target}.tar.gz",
                (i + 1).to_string().repeat(64)
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn formula() -> String {
    let mut text = String::from("class Gigastt < Formula\n  version \"2.21.0\"\n");
    for target in homebrew::TARGETS {
        text.push_str(&format!("      url \"https://github.com/ekhodzitsky/gigastt/releases/download/v2.21.0/gigastt-2.21.0-{target}.tar.gz\"\n      sha256 \"{}\"\n", "a".repeat(64)));
    }
    text.push_str("  def install\n    bin.install \"gigastt\"\n  end\nend\n");
    text
}

#[test]
fn test_formula_idempotent_and_fails_closed() {
    let formula = formula();
    let sums = checksums();
    let updated = homebrew::rewrite(&formula, "v2.22.0", &sums).unwrap();
    assert_eq!(
        homebrew::rewrite(&updated, "v2.22.0", &sums).unwrap(),
        updated
    );
    for (i, target) in homebrew::TARGETS.iter().enumerate() {
        assert!(updated.contains(&format!(
            "v2.22.0/gigastt-2.22.0-{target}.tar.gz\"\n      sha256 \"{}\"",
            (i + 1).to_string().repeat(64)
        )));
    }
    assert_eq!(
        formula.split("  def install").last(),
        updated.split("  def install").last()
    );
    for invalid in [
        sums.lines().next().unwrap().into(),
        format!("{sums}\n{}", sums.lines().next().unwrap()),
        sums.replace(&"1".repeat(64), "bad"),
    ] {
        assert!(homebrew::rewrite(&formula, "v2.22.0", &invalid).is_err());
    }
    assert!(
        homebrew::rewrite(
            &formula.replace("  version", "  old_version"),
            "v2.22.0",
            &sums
        )
        .is_err()
    );
    assert!(homebrew::rewrite(&format!("{formula}{formula}"), "v2.22.0", &sums).is_err());
}

#[test]
fn test_invalid_formula_input_does_not_write() {
    let directory = tempfile::tempdir().unwrap();
    let formula_path = directory.path().join("formula.rb");
    let sums_path = directory.path().join("SHA256SUMS.txt");
    let original = formula();
    std::fs::write(&formula_path, &original).unwrap();
    std::fs::write(&sums_path, checksums().replace(&"3".repeat(64), "invalid")).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_update-homebrew-formula"))
        .args([
            "v2.22.0",
            sums_path.to_str().unwrap(),
            "--formula",
            formula_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert_eq!(std::fs::read_to_string(formula_path).unwrap(), original);
}

#[test]
fn test_status_scopes_and_missing_jobs() {
    assert_eq!(
        statuses::updates("ci", None).unwrap(),
        [
            ("Format", "pending"),
            ("Clippy", "pending"),
            ("Unit Tests", "pending"),
            ("Model smoke", "pending")
        ]
    );
    let needs = json!({"status-start": {"result": "success"}, "fmt": {"result":"success"},
        "clippy":{"result":"failure"}, "unit-tests":{"result":"cancelled"}, "model-smoke":{"result":"success"}});
    assert_eq!(
        statuses::updates("ci-quick", Some(&needs)).unwrap(),
        [
            ("Format", "success"),
            ("Clippy", "failure"),
            ("Unit Tests", "failure")
        ]
    );
    assert_eq!(
        statuses::updates("ci-model", Some(&needs)).unwrap(),
        [("Model smoke", "success")]
    );
    assert_eq!(
        statuses::updates("publication", Some(&json!({}))).unwrap(),
        [("Public content", "failure")]
    );
    assert_eq!(
        statuses::updates(
            "publication",
            Some(&json!({"public-content":{"result":"success"}}))
        )
        .unwrap(),
        [("Public content", "success")]
    );
    assert!(statuses::updates("other", None).is_err());
}

#[test]
fn test_status_initialization_fails_closed() {
    for state in ["missing", "failure", "cancelled", "skipped"] {
        let needs = json!({"status-start":{"result":state}, "fmt":{"result":"success"},
            "clippy":{"result":"success"}, "unit-tests":{"result":"success"}, "model-smoke":{"result":"success"}});
        assert_eq!(
            statuses::updates("ci-quick", Some(&needs)).unwrap(),
            [
                ("Format", "failure"),
                ("Clippy", "failure"),
                ("Unit Tests", "failure")
            ]
        );
        assert_eq!(
            statuses::updates("ci-model", Some(&needs)).unwrap(),
            [("Model smoke", "failure")]
        );
    }
}

#[cfg(unix)]
#[test]
fn test_status_cli_posts_only_requested_context_to_exact_sha() {
    use std::os::unix::fs::PermissionsExt;
    let directory = tempfile::tempdir().unwrap();
    let gh = directory.path().join("gh");
    std::fs::write(&gh,
        "#!/bin/sh\nprintf '%s\\n' \"$*\" >> \"$RECORDED_ARGS\"\ncat >> \"$RECORDED_PAYLOAD\"\nprintf '\\n' >> \"$RECORDED_PAYLOAD\"\n").unwrap();
    std::fs::set_permissions(&gh, std::fs::Permissions::from_mode(0o755)).unwrap();
    let args = directory.path().join("args");
    let payload = directory.path().join("payload");
    let path = format!("{}:/usr/bin:/bin", directory.path().display());
    let head = "a".repeat(40);
    let results = json!({"status-start":{"result":"success"}, "fmt":{"result":"success"},
        "model-smoke":{"result":"success"}});
    let output = Command::new(env!("CARGO_BIN_EXE_manual-statuses"))
        .arg("ci-model")
        .env("PATH", path)
        .env("GITHUB_SHA", &head)
        .env("GITHUB_REPOSITORY", "example/gigastt")
        .env("GITHUB_RUN_ID", "1234")
        .env("GITHUB_SERVER_URL", "https://github.com")
        .env("GITHUB_RUN_ATTEMPT", "2")
        .env("JOB_RESULTS", results.to_string())
        .env("RECORDED_ARGS", &args)
        .env("RECORDED_PAYLOAD", &payload)
        .output()
        .unwrap();
    assert_success(&output);
    assert_eq!(
        std::fs::read_to_string(args).unwrap(),
        format!("api --method POST repos/example/gigastt/statuses/{head} --input -\n")
    );
    let actual: serde_json::Value =
        serde_json::from_slice(&std::fs::read(payload).unwrap()).unwrap();
    assert_eq!(
        actual,
        json!({"context":"Model smoke","state":"success",
        "description":"Manual workflow: success",
        "target_url":"https://github.com/example/gigastt/actions/runs/1234"})
    );
}
