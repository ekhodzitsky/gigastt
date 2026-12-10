//! Exact Git ownership and scoped overlay regression fixtures.
use crate::{
    BENCH, EXAMPLE, EXPECTED_STATUS, MANIFEST, OVERLAY, TOKENIZER, digest,
    identity::{Overlay, Repository, status},
    sha,
};
use std::{
    fs,
    path::{Path, PathBuf},
};

pub(super) struct Fixture {
    pub(super) _temp: tempfile::TempDir,
    pub(super) root: PathBuf,
    pub(super) source: PathBuf,
    pub(super) revision: String,
    pub(super) bench_sha: String,
}

fn git(root: &Path, args: &[&str]) -> String {
    let output = crate::git_command(root).args(args).output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap().trim().to_owned()
}

fn write(root: &Path, path: &str, bytes: &[u8]) {
    let path = root.join(path);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, bytes).unwrap();
}

fn initialize(root: &Path, profile: &str) {
    write(root, MANIFEST, b"fixture-manifest\n");
    write(root, TOKENIZER, b"fixture-tokenizer\n");
    write(root, BENCH, b"fixture-bench\n");
    write(root, "Cargo.lock", b"lock\n");
    write(root, "Cargo.toml", profile.as_bytes());
    write(
        root,
        "rust-toolchain.toml",
        b"[toolchain]\nchannel=\"stable\"\n",
    );
    git(root, &["init", "-q"]);
    git(root, &["add", "."]);
    git(
        root,
        &[
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qm",
            "fixture",
        ],
    );
}

impl Fixture {
    pub(super) fn new(profile: &str) -> Self {
        let temp = tempfile::tempdir().unwrap();
        let top = temp.path().canonicalize().unwrap();
        let root = top.join("repo");
        fs::create_dir(&root).unwrap();
        let source = top.join("detached");
        initialize(&root, profile);
        let revision = git(&root, &["rev-parse", "HEAD"]);
        git(
            &root,
            &[
                "worktree",
                "add",
                "--detach",
                source.to_str().unwrap(),
                &revision,
            ],
        );
        fs::create_dir_all(source.join(EXAMPLE).parent().unwrap()).unwrap();
        let bench_sha = sha(&root.join(BENCH)).unwrap();
        Self {
            _temp: temp,
            root,
            source,
            revision,
            bench_sha,
        }
    }

    pub(super) fn repo(&self) -> Repository<'_> {
        Repository::fixture(&self.root, &self.bench_sha)
    }
}

#[test]
fn test_clean_detached_source_and_exact_overlay() {
    let fixture = Fixture::new("[profile.release]\nlto=true\ncodegen-units=1\nstrip=true\n");
    let repo = fixture.repo();
    let identity = repo
        .validate_owned_source(&fixture.source, &fixture.revision)
        .unwrap();
    assert_eq!(repo.source_identity(&fixture.revision).unwrap(), identity);
    assert!(
        repo.validate_owned_source(&fixture.root, &fixture.revision)
            .is_err()
    );
    let original = fs::read(fixture.source.join(MANIFEST)).unwrap();
    let wrapper = b"fixture-wrapper";
    let overlay = Overlay {
        source: &fixture.source,
        original,
        wrapper,
        identity: &identity,
    };
    write(&fixture.source, MANIFEST, &overlay.appended());
    write(&fixture.source, EXAMPLE, wrapper);
    let receipt = fixture._temp.path().join("status.nul");
    overlay.checked(&receipt).unwrap();
    assert_eq!(fs::read(&receipt).unwrap(), EXPECTED_STATUS);
    write(&fixture.source, "unexpected", b"x");
    assert!(overlay.checked(&receipt).is_err());
    assert!(!status(&fixture.source).unwrap().is_empty());
}

#[test]
fn test_profile_benchmark_and_overlay_pins_fail_closed() {
    let fixture = Fixture::new("[profile.release]\nlto=false\ncodegen-units=1\nstrip=true\n");
    assert!(fixture.repo().source_identity(&fixture.revision).is_err());
    let fixture = Fixture::new("[profile.release]\nlto=true\ncodegen-units=1\nstrip=true\n");
    let wrong = "0".repeat(64);
    assert!(
        Repository::fixture(&fixture.root, &wrong)
            .source_identity(&fixture.revision)
            .is_err()
    );
    let repo = fixture.repo();
    let identity = repo.source_identity(&fixture.revision).unwrap();
    let original = fs::read(fixture.source.join(MANIFEST)).unwrap();
    let wrapper = b"fixture-wrapper";
    let overlay = Overlay {
        source: &fixture.source,
        original,
        wrapper,
        identity: &identity,
    };
    let mut altered = overlay.appended();
    altered.push(b'x');
    write(&fixture.source, MANIFEST, &altered);
    write(&fixture.source, EXAMPLE, wrapper);
    assert!(
        overlay
            .checked(&fixture._temp.path().join("status.nul"))
            .is_err()
    );
    assert_ne!(digest(&altered), digest(OVERLAY));
}

#[test]
fn test_exact_qualified_compiler_required() {
    use crate::identity::{RUSTC_VERSION, TOOLCHAIN, compiler_identity_with};
    assert!(compiler_identity_with(None, &|_| panic!("must not run commands")).is_err());
    let mismatched = |args: &[&str]| -> anyhow::Result<String> {
        Ok(match args {
            ["rustup", "show", "active-toolchain"] => format!("{TOOLCHAIN} (override)"),
            ["rustc", "-vV"] => "commit-hash: wrong".to_owned(),
            ["rustc", "-V"] => RUSTC_VERSION.to_owned(),
            _ => panic!("unexpected compiler command"),
        })
    };
    assert!(compiler_identity_with(Some(TOOLCHAIN), &mismatched).is_err());
}
