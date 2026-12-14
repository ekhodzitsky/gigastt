//! Exercise actual accepted Git ancestry, bounded history and exact trusted policy tree.

use gigastt_identity_tools::{
    MAX_ACCEPTED_ANCHORS, SELF, WORKFLOW,
    commands::Context,
    git::{AcceptedAnchors, check_paths, source_identity},
};
use std::fs;

const ALLOWED: &str = "docs/cli.md";
const DOC: &str = "docs/performance-regressions.md";

struct Fixture {
    _temp: tempfile::TempDir,
    context: Context,
}

impl Fixture {
    fn new() -> Self {
        let _temp = tempfile::tempdir().unwrap();
        let mut context = Context::current().unwrap();
        context.root = _temp.path().canonicalize().unwrap();
        context
            .environment
            .insert("GIT_CONFIG_NOSYSTEM".to_owned(), "1".to_owned());
        context
            .environment
            .insert("GIT_CONFIG_GLOBAL".to_owned(), "/dev/null".to_owned());
        context.environment.remove("GIT_DIR");
        context.environment.remove("GIT_WORK_TREE");
        let this = Self { _temp, context };
        this.git(&["init", "-b", "main"]);
        this.git(&["config", "user.name", "Test"]);
        this.git(&["config", "user.email", "test@example.invalid"]);
        this.git(&["config", "core.hooksPath", "/dev/null"]);
        this.write(&format!("{SELF}/src/lib.rs"), "trusted policy");
        this.write(&format!("{SELF}/Cargo.lock"), "trusted lock");
        this.write(
            WORKFLOW,
            "name: CI\njobs:\n  hack:\n    run: old\n  bench:\n    run: actual\n",
        );
        this.write(ALLOWED, "before");
        this.write(DOC, "old");
        this.write("Cargo.lock", "original");
        this.git(&["add", "."]);
        this.git(&["commit", "-m", "initial"]);
        this
    }

    fn git(&self, args: &[&str]) -> String {
        self.context.git(args).unwrap()
    }

    fn write(&self, name: &str, value: &str) {
        let path = self.context.root.join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, value).unwrap();
    }

    fn head(&self) -> String {
        self.git(&["rev-parse", "HEAD"])
    }

    fn branch(&self, branch: &str) {
        self.git(&["switch", "-c", branch]);
    }

    fn switch(&self, branch: &str) {
        self.git(&["switch", branch]);
    }

    fn modify(&self, path: &str, value: &str) -> String {
        self.write(path, value);
        self.git(&["commit", "-am", "change"]);
        self.head()
    }

    fn merge(&self, branch: &str) -> String {
        self.git(&["merge", "--no-ff", branch, "-m", "accepted"]);
        self.head()
    }

    fn first_merge(&self) -> (String, String, String) {
        let previous = self.head();
        self.branch("measured");
        let measured = self.modify("Cargo.lock", "accepted");
        self.switch("main");
        let base = self.merge("measured");
        (previous, measured, base)
    }

    fn candidates(&self, base: &str) -> (String, String) {
        self.branch("candidate");
        let head = self.modify(ALLOWED, "after");
        assert!(source_identity(&self.context, base, &head).is_ok());
        self.switch("main");
        let accepted = self.merge("candidate");
        (head, accepted)
    }

    fn anchors(&self, base: &str, head: &str) -> Vec<(String, String)> {
        let mut anchors = AcceptedAnchors::new(&self.context, base, head).unwrap();
        let mut values = Vec::new();
        while let Some(anchor) = anchors.next_anchor().unwrap() {
            values.push(anchor);
        }
        values
    }
}

#[test]
fn test_only_reviewed_modified_paths() {
    assert!(check_paths(&[("M", ALLOWED), ("M", DOC)]).is_ok());
    for item in [
        ("A", ALLOWED),
        ("D", DOC),
        ("M", "Cargo.lock"),
        ("M", "crates/gigastt-core/build.rs"),
        ("M", "models/templates/model.toml"),
        ("M", "docs/new.md"),
        ("M", "docs/openapi.yaml"),
        ("M", "scripts/feature_powerset.py"),
        ("M", "scripts/ci/feature-tools/src/lib.rs"),
        ("M", "benchmark/README.md"),
        ("M", SELF),
        ("M", WORKFLOW),
    ] {
        assert!(check_paths(&[item]).is_err(), "{item:?}");
    }
    assert!(check_paths(&[]).is_err());
    assert!(check_paths(&[("M", ALLOWED), ("M", "Cargo.toml")]).is_err());
}

#[test]
fn test_exact_accepted_tree_and_older_anchors() {
    let f = Fixture::new();
    let (previous, measured, base) = f.first_merge();
    let (candidate, accepted) = f.candidates(&base);
    f.branch("followup");
    let followup = f.modify(ALLOWED, "next");
    assert_eq!(
        f.anchors(&accepted, &followup),
        [(candidate, base), (measured, previous)]
    );
    f.modify(&format!("{SELF}/src/lib.rs"), "temporary change");
    let restored = f.modify(&format!("{SELF}/src/lib.rs"), "trusted policy");
    assert!(source_identity(&f.context, &accepted, &restored).is_err());
}

#[test]
fn test_policy_lock_or_workflow_change_requires_physical() {
    let f = Fixture::new();
    let (_, _, base) = f.first_merge();
    f.branch("candidate");
    let head = f.modify(&format!("{SELF}/Cargo.lock"), "untrusted lock");
    assert!(source_identity(&f.context, &base, &head).is_err());
    let head = f.modify(WORKFLOW, "different workflow");
    assert!(source_identity(&f.context, &base, &head).is_err());
}

#[test]
fn test_second_parent_and_hidden_side_history_rejected() {
    let f = Fixture::new();
    let (_, _, base) = f.first_merge();
    let (_, accepted) = f.candidates(&base);
    f.git(&["switch", "-c", "outside", &base]);
    f.modify(DOC, "unrelated");
    let head = f.merge(&accepted);
    assert!(source_identity(&f.context, &accepted, &head).is_err());
    f.git(&["switch", "-c", "side", &accepted]);
    f.modify("Cargo.lock", "temporary lock");
    f.modify("Cargo.lock", "accepted");
    f.modify(DOC, "side docs");
    f.git(&["switch", "-c", "merge-candidate", &accepted]);
    let merge = f.merge("side");
    assert!(source_identity(&f.context, &accepted, &merge).is_err());
}

#[test]
fn test_accepted_lock_change_and_revert_stop_anchor_search() {
    let f = Fixture::new();
    let _ = f.first_merge();
    f.branch("lock-change");
    f.modify("Cargo.lock", "different");
    f.switch("main");
    let changed = f.merge("lock-change");
    f.branch("lock-revert");
    let reverted = f.modify("Cargo.lock", "accepted");
    f.switch("main");
    let accepted = f.merge("lock-revert");
    f.branch("after-revert");
    let after = f.modify(DOC, "allowed");
    assert_eq!(f.anchors(&accepted, &after), [(reverted, changed)]);
}

#[test]
fn test_anchor_inventory_bounded() {
    let f = Fixture::new();
    let (_, _, mut base) = f.first_merge();
    for index in 0..MAX_ACCEPTED_ANCHORS + 2 {
        let name = format!("anchor-{index}");
        f.branch(&name);
        f.modify(ALLOWED, &format!("anchor {index}"));
        f.switch("main");
        base = f.merge(&name);
    }
    f.branch("candidate");
    let head = f.modify(ALLOWED, "last");
    assert_eq!(f.anchors(&base, &head).len(), MAX_ACCEPTED_ANCHORS);
}
