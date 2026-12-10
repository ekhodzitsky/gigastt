//! Exercise publication checks against real temporary repositories.

use serde_json::{Value, json};
use std::{
    fs,
    io::Write,
    path::Path,
    process::{Command, Output, Stdio},
};
use tempfile::TempDir;

const ZERO: &str = "0000000000000000000000000000000000000000";
const MISSING: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

struct Repo {
    temp: TempDir,
}

impl Repo {
    fn new() -> Self {
        let repo = Self {
            temp: tempfile::tempdir().unwrap(),
        };
        repo.git(&["init", "-q", "-b", "main"]);
        repo.git(&["config", "user.name", "Test"]);
        repo.git(&["config", "user.email", "test@example.invalid"]);
        repo.git(&["config", "core.hooksPath", "empty-hooks"]);
        repo.git(&["config", "core.excludesFile", "empty-excludes"]);
        repo.write("readme.txt", "Public documentation\n");
        repo.commit("Initial documentation");
        repo
    }

    fn root(&self) -> &Path {
        self.temp.path()
    }

    fn git(&self, args: &[&str]) -> String {
        let result = Command::new("git")
            .args(args)
            .current_dir(self.root())
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        String::from_utf8(result.stdout).unwrap().trim().into()
    }

    fn write(&self, path: &str, data: impl AsRef<[u8]>) {
        let path = self.root().join(path);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, data).unwrap();
    }

    fn commit(&self, message: &str) {
        self.git(&["add", "."]);
        self.git(&["commit", "--allow-empty", "-qm", message]);
    }

    fn head(&self) -> String {
        self.git(&["rev-parse", "HEAD"])
    }

    fn guard(&self, args: &[&str], input: &str) -> Output {
        let mut child = Command::new(env!("CARGO_BIN_EXE_check-publication"))
            .args(args)
            .current_dir(self.root())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(input.as_bytes())
            .unwrap();
        child.wait_with_output().unwrap()
    }

    fn event(&self, payload: Value) -> Output {
        self.write("event.json", payload.to_string());
        self.guard(&["--event-file", "event.json"], "")
    }

    fn push_event(&self, before: &str, after: &str) -> Output {
        self.event(json!({"before": before, "after": after, "ref": "refs/heads/main"}))
    }
}

fn private_value() -> String {
    format!("{}-{}", "TASK", 123)
}

fn check(output: Output, code: i32, diagnostic: &str) {
    assert_eq!(
        output.status.code(),
        Some(code),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    if !diagnostic.is_empty() {
        assert!(String::from_utf8_lossy(&output.stderr).contains(diagnostic));
    }
}

#[test]
fn test_force_added_ignored_paths_and_private_directories() {
    let repo = Repo::new();
    for path in [
        ".serena/cache.bin",
        "nested/.serena/memories/note.md",
        ".codex/state.json",
        ".cursor/session.json",
        ".claude/settings.json",
        ".agents/notes.md",
        ".grok/state.json",
        ".omx/state.json",
        ".aider.chat.history.md",
        "nested/.aider.tags.cache.v4/index",
        ".idea/workspace.xml",
        ".vscode/settings.json",
        "skills-lock.json",
        ".gigastt/models/cache.bin",
    ] {
        repo.write(path, b"local state\0");
        repo.git(&["add", "-f", path]);
        check(repo.guard(&[], ""), 1, "local tool state");
        repo.git(&["rm", "--cached", path]);
        fs::remove_file(repo.root().join(path)).unwrap();
    }
    for directory in ["backlog", "specs", "roadmap"] {
        let path = format!("{directory}/notes.md");
        repo.write(&path, "Private plan");
        repo.git(&["add", "-f", &path]);
        check(repo.guard(&[], ""), 1, "private planning directory");
        repo.git(&["rm", "--cached", &path]);
        fs::remove_file(repo.root().join(path)).unwrap();
    }
}

#[test]
fn test_deleted_state_in_history_and_gitlink() {
    let repo = Repo::new();
    let base = repo.head();
    repo.write(".serena/memory.md", "Local memory");
    repo.commit("Add local fixture");
    repo.git(&["rm", ".serena/memory.md"]);
    repo.commit("Remove fixture");
    let head = repo.head();
    let line = format!("refs/heads/main {head} refs/heads/main {base}\n");
    check(repo.guard(&["--pre-push"], &line), 1, "local tool state");

    let repo = Repo::new();
    let base = repo.head();
    repo.git(&[
        "update-index",
        "--add",
        "--cacheinfo",
        &format!("160000,{base},.serena"),
    ]);
    check(repo.guard(&[], ""), 1, "local tool state");
    repo.git(&["commit", "-qm", "Add gitlink fixture"]);
    let tip = repo.head();
    repo.git(&["update-ref", "refs/remotes/origin/fixture", &tip]);
    repo.git(&["checkout", "-q", "--detach", &base]);
    let line = format!("refs/heads/main {tip} refs/heads/new {ZERO}\n");
    check(repo.guard(&["--pre-push"], &line), 1, "local tool state");
}

#[test]
fn test_index_branch_and_commit_message() {
    let repo = Repo::new();
    repo.write("readme.txt", private_value());
    repo.git(&["add", "."]);
    repo.write("readme.txt", "Clean working copy");
    check(repo.guard(&[], ""), 1, "readme.txt");
    repo.git(&["add", "."]);
    check(repo.guard(&[], ""), 0, "");
    let branch = format!("fix/{}", private_value().to_lowercase());
    repo.git(&["checkout", "-qb", &branch]);
    check(repo.guard(&[], ""), 1, "branch");
    repo.git(&["checkout", "main"]);
    repo.write("message.txt", format!("Fix {}", private_value()));
    check(
        repo.guard(&["--commit-message-file", "message.txt"], ""),
        1,
        "proposed commit message",
    );
}

#[test]
fn test_reverted_intermediate_commit_still_checked() {
    let repo = Repo::new();
    let base = repo.head();
    repo.write("readme.txt", private_value());
    repo.commit("Add notes");
    repo.write("readme.txt", "Public documentation");
    repo.commit("Restore documentation");
    check(
        repo.guard(&["--commit-range", &format!("{base}..HEAD")], ""),
        1,
        "readme.txt",
    );
}

#[test]
fn test_commit_body_and_pr_metadata() {
    let repo = Repo::new();
    let base = repo.head();
    repo.commit(&format!("Fix behavior\n\n{}", private_value()));
    check(
        repo.guard(&["--commit-range", &format!("{base}..HEAD")], ""),
        1,
        "commit message",
    );
    for field in ["title", "body"] {
        let mut payload = json!({"pull_request": {
            "title": "Public change", "body": "Public description",
            "head": {"ref": "fix/public", "sha": repo.head()}, "base": {"sha": base}
        }});
        payload["pull_request"][field] = json!(private_value());
        check(repo.event(payload), 1, &format!("pull request {field}"));
    }
}

#[test]
fn test_clean_push_and_pr_event() {
    let repo = Repo::new();
    let head = repo.head();
    let line = format!("refs/heads/main {head} refs/heads/main {ZERO}\n");
    check(repo.guard(&["--pre-push"], &line), 0, "");
    let bad_ref = format!("refs/heads/fix/{}", private_value().to_lowercase());
    let line = format!("{bad_ref} {head} {bad_ref} {ZERO}\n");
    check(repo.guard(&["--pre-push"], &line), 1, "local ref");
    check(
        repo.event(json!({"pull_request": {
            "title": "Public change", "body": "Fix #123",
            "head": {"ref": "fix/public", "sha": head}, "base": {"sha": head}
        }})),
        0,
        "",
    );
    check(repo.push_event(MISSING, &head), 0, "");
}

#[test]
fn test_rewritten_push_rejects_reverted_content() {
    let repo = Repo::new();
    repo.write("readme.txt", private_value());
    repo.commit("Add documentation");
    repo.git(&["revert", "--no-edit", "HEAD"]);
    check(repo.push_event(MISSING, &repo.head()), 1, "readme.txt");

    let repo = Repo::new();
    repo.write("specs/notes.md", "Private planning");
    repo.commit("Add documentation");
    repo.git(&["revert", "--no-edit", "HEAD"]);
    check(
        repo.push_event(MISSING, &repo.head()),
        1,
        "private planning directory",
    );
}

#[test]
fn test_rewritten_and_initial_push_check_all_messages() {
    let repo = Repo::new();
    repo.commit(&format!("Legacy note {}", private_value()));
    let base = repo.head();
    repo.commit("Public update");
    let head = repo.head();
    check(repo.push_event(&base, &head), 0, "");
    for before in [MISSING, ZERO] {
        check(repo.push_event(before, &head), 1, "commit message");
    }
}

#[test]
fn test_missing_or_noncommit_tip_fails_closed() {
    let repo = Repo::new();
    let base = repo.head();
    let blob = repo.git(&["rev-parse", "HEAD:readme.txt"]);
    for before in [&base[..], MISSING, ZERO] {
        for after in ["bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", &blob] {
            check(repo.push_event(before, after), 2, "could not complete");
        }
    }
    check(repo.push_event(MISSING, ZERO), 0, "");
    check(
        repo.guard(&["--pre-push"], "malformed ref\n"),
        2,
        "could not complete",
    );
}

#[test]
fn test_annotated_tag_and_existing_tip_checked() {
    let repo = Repo::new();
    repo.git(&["tag", "-a", "v1.0.0", "-m", &private_value()]);
    let tag = repo.git(&["rev-parse", "v1.0.0"]);
    let line = format!("refs/tags/v1.0.0 {tag} refs/tags/v1.0.0 {ZERO}\n");
    check(repo.guard(&["--pre-push"], &line), 1, "tag annotation");
    repo.git(&["checkout", "-qb", "private"]);
    repo.write("readme.txt", private_value());
    repo.commit("Private fixture");
    let head = repo.head();
    repo.git(&["update-ref", "refs/remotes/origin/private", &head]);
    repo.git(&["checkout", "main"]);
    let line = format!("refs/heads/private {head} refs/heads/new {ZERO}\n");
    check(repo.guard(&["--pre-push"], &line), 1, "readme.txt");
}

#[test]
fn test_merge_resolution_cannot_hide_changed_blob() {
    let repo = Repo::new();
    repo.git(&["checkout", "-qb", "feature"]);
    repo.write("readme.txt", "Feature wording");
    repo.commit("Feature documentation");
    repo.git(&["checkout", "main"]);
    repo.write("readme.txt", "Main wording");
    repo.commit("Main documentation");
    let conflict = Command::new("git")
        .args(["merge", "feature"])
        .current_dir(repo.root())
        .output()
        .unwrap();
    assert!(!conflict.status.success());
    check(repo.guard(&[], ""), 2, "could not complete");
    repo.write("readme.txt", private_value());
    repo.commit("Resolve documentation");
    repo.write("readme.txt", "Public documentation");
    repo.git(&["add", "."]);
    check(
        repo.guard(&["--commit-range", "HEAD^..HEAD"], ""),
        1,
        "readme.txt",
    );
}

#[test]
fn test_reviewed_pr_must_match_exact_ci_sha_and_repository() {
    let repo = Repo::new();
    let head = repo.head();
    let payload = json!({"pull_request": {
        "title": "Public change", "body": null,
        "head": {"ref": "fix/public", "sha": head},
        "base": {"sha": head, "repo": {"full_name": "owner/project"}}
    }});
    repo.write("event.json", payload.to_string());
    for (sha, name, code) in [
        (&head[..], "owner/project", 0),
        (MISSING, "owner/project", 1),
        (&head[..], "other/project", 1),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_check-publication"))
            .args(["--event-file", "event.json", "--require-reviewed-pr"])
            .current_dir(repo.root())
            .env("GITHUB_SHA", sha)
            .env("GITHUB_REPOSITORY", name)
            .output()
            .unwrap();
        let diagnostic = if code == 1 {
            "Pull request does not match this checked-out source"
        } else {
            ""
        };
        check(output, code, diagnostic);
    }
}
