//! Require immutable worktree identity, exact dedicated executable receipts and failure cleanup.

mod common;
use common::config;
use gigastt_asr_tools::{PROBE, affinity, build, commands, measurement::worktrees::with_worktrees};
use serde_json::{Value, json};
use std::{fs, path::PathBuf, process::Command, time::Duration};

struct ArtifactFixture {
    root: tempfile::TempDir,
    tree: PathBuf,
    target: PathBuf,
    binary: PathBuf,
    row: Value,
    finish: Value,
    command: Vec<String>,
}

impl ArtifactFixture {
    fn new() -> Self {
        let root = tempfile::tempdir().unwrap();
        let home = root.path().canonicalize().unwrap();
        let tree = home.join("source tree");
        let package = tree.join("crates/gigastt-core");
        fs::create_dir_all(&package).unwrap();
        fs::write(
            tree.join("Cargo.toml"),
            "[workspace.package]\nversion = \"2.24.0\"\n",
        )
        .unwrap();
        fs::write(package.join("Cargo.toml"),"[package]\nversion.workspace = true\n[features]\ndefault = [\"file-decode\"]\nfile-decode = []\n").unwrap();
        let role =
            build::build_role_args(&tree, &home.join("targets"), "candidate", &"b".repeat(40))
                .unwrap();
        let target = role.target;
        let binary = target.join("release/deps/probe");
        fs::create_dir_all(binary.parent().unwrap()).unwrap();
        fs::write(&binary, b"fixture").unwrap();
        let uri = build::file_uri(&package).unwrap();
        let row = json!({"reason":"compiler-artifact","package_id":format!("path+{uri}#2.24.0"),
            "profile":{"opt_level":"3","debuginfo":0,"debug_assertions":false,"overflow_checks":false,"test":true},
            "features":["default","file-decode"],"fresh":false,"executable":binary,
            "target":{"name":"asr_revision_probe","kind":["test"],"crate_types":["bin"],"src_path":tree.join(PROBE),"test":true}});
        let finish = json!({"reason":"build-finished","success":true});
        Self {
            root,
            tree,
            target,
            binary,
            row,
            finish,
            command: role.command,
        }
    }

    fn verify(&self, row: &Value) -> anyhow::Result<PathBuf> {
        build::dedicated_executable(
            &[row.clone(), self.finish.clone()],
            &self.tree,
            &self.target,
        )
    }
}

#[cfg(unix)]
#[test]
fn test_dedicated_probe_artifact_identity_and_mutations() {
    let f = ArtifactFixture::new();
    assert_eq!(f.verify(&f.row).unwrap(), f.binary);
    for (key, value) in [
        ("fresh", json!(true)),
        ("features", json!([])),
        ("package_id", json!("other")),
        ("profile", json!({"test":true})),
        ("executable", json!(f.root.path().join("other"))),
    ] {
        let mut row = f.row.clone();
        row[key] = value;
        assert!(f.verify(&row).is_err(), "{key}");
    }
    for (key, value) in [
        ("kind", json!(["rlib"])),
        ("src_path", json!(f.tree.join("src/lib.rs"))),
    ] {
        let mut row = f.row.clone();
        row["target"][key] = value;
        assert!(f.verify(&row).is_err(), "{key}");
    }
    let mut failed = f.finish.clone();
    failed["success"] = json!(false);
    for invalid in [
        vec![f.row.clone(), f.row.clone(), f.finish.clone()],
        vec![f.row.clone()],
        vec![f.row.clone(), failed],
    ] {
        assert!(build::dedicated_executable(&invalid, &f.tree, &f.target).is_err());
    }
}

#[cfg(unix)]
#[test]
fn test_role_targets_isolated_and_exact_native_command() {
    let f = ArtifactFixture::new();
    assert_eq!(
        &f.command[f.command.len() - 4..],
        [
            "--test",
            "asr_revision_probe",
            "--no-run",
            "--message-format=json"
        ]
    );
    for (side, revision) in [("base", "b".repeat(40)), ("candidate", "a".repeat(40))] {
        assert_ne!(
            build::build_role_args(&f.tree, &f.root.path().join("targets"), side, &revision)
                .unwrap()
                .target,
            f.target
        );
    }
    assert!(
        build::build_role_args(
            &f.tree,
            &f.tree.join("targets"),
            "candidate",
            &"b".repeat(40)
        )
        .is_err()
    );
    assert!(
        build::build_role_args(
            &f.tree,
            &f.root.path().join("targets"),
            "other",
            &"b".repeat(40)
        )
        .is_err()
    );
}

#[test]
fn test_dedicated_probe_exact_listing_and_execution() {
    build::check_listing("test_asr_revision_probe: test\n\n1 test, 0 benchmarks\n").unwrap();
    build::check_invocation("test test_asr_revision_probe ... ok\n\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out").unwrap();
    assert!(
        build::check_listing(
            "inference::engine::test_asr_revision_probe: test\n\n1 test, 0 benchmarks"
        )
        .is_err()
    );
    assert!(build::check_invocation("test test_asr_revision_probe ... FAILED").is_err());
}

struct GitFixture {
    _temp: tempfile::TempDir,
    root: PathBuf,
    revision: String,
}

impl GitFixture {
    fn new() -> Self {
        let _temp = tempfile::tempdir().unwrap();
        let root = _temp.path().canonicalize().unwrap();
        commands::run(&root, &["git", "init", "-q"]).unwrap();
        commands::run(&root, &["git", "config", "user.name", "Fixture"]).unwrap();
        commands::run(
            &root,
            &["git", "config", "user.email", "fixture@example.invalid"],
        )
        .unwrap();
        commands::run(&root, &["git", "config", "core.hooksPath", "/dev/null"]).unwrap();
        commands::run(&root, &["git", "config", "commit.gpgsign", "false"]).unwrap();
        let fixture = root.join(PROBE).with_file_name("fixture.rs");
        fs::create_dir_all(fixture.parent().unwrap()).unwrap();
        fs::write(fixture, "// fixture\n").unwrap();
        fs::create_dir(root.join(".cargo")).unwrap();
        fs::write(root.join(".cargo/config.toml"), "# revision configuration").unwrap();
        commands::run(&root, &["git", "add", "."]).unwrap();
        commands::run(&root, &["git", "commit", "-qm", "fixture"]).unwrap();
        let revision = commands::text(&root, &["git", "rev-parse", "HEAD"]).unwrap();
        Self {
            _temp,
            root,
            revision,
        }
    }
}

#[test]
fn test_dedicated_probe_overlay_exact_and_clean() {
    let f = GitFixture::new();
    let harness = fs::read(
        config()
            .root
            .join("scripts/benchmarks/asr-tools/asr-revision-probe.rs"),
    )
    .unwrap();
    assert!(build::install_probe(&f.root, &f.root, &"a".repeat(40), &harness).is_err());
    build::install_probe(&f.root, &f.root, &f.revision, &harness).unwrap();
    assert_eq!(fs::read(f.root.join(PROBE)).unwrap(), harness);
    assert!(build::install_probe(&f.root, &f.root, &f.revision, &harness).is_err());
}

#[cfg(unix)]
#[test]
fn test_build_failure_retains_logs_and_cleans_up_worktree() {
    let f = GitFixture::new();
    let stage = tempfile::tempdir().unwrap();
    let tree = stage.path().join("detached");
    let stdout = stage.path().join("build.jsonl");
    let stderr = stage.path().join("build.stderr");
    let failure = with_worktrees(&f.root, |trees| {
        trees.add(&tree, &f.revision)?;
        build::install_probe(&f.root, &tree, &f.revision, b"test probe")?;
        assert_eq!(
            fs::read_to_string(tree.join(".cargo/config.toml"))?,
            "# revision configuration"
        );
        assert!(tree.join(PROBE).is_file());
        let mut child = Command::new("sh");
        child
            .current_dir(&tree)
            .args(["-c", "cat .cargo/config.toml; echo failed >&2; exit 17"]);
        commands::logged(&mut child, &stdout, &stderr, Duration::from_secs(10))
    });
    assert!(failure.is_err());
    assert!(!tree.exists());
    assert_eq!(
        fs::read_to_string(stdout).unwrap(),
        "# revision configuration"
    );
    assert_eq!(fs::read_to_string(stderr).unwrap(), "failed\n");
}

#[test]
fn test_affinity_restored_after_failure() {
    let mut calls = Vec::new();
    let result: anyhow::Result<()> = affinity::pin_with(
        &[5, 7, 8],
        |cpus| {
            calls.push(cpus.to_vec());
            Ok(())
        },
        |cpus| {
            assert_eq!(cpus, [5, 7]);
            anyhow::bail!("failed subprocess")
        },
    );
    assert!(result.is_err());
    assert_eq!(calls, [vec![5, 7], vec![5, 7, 8]]);
}

#[cfg(target_os = "linux")]
#[test]
fn test_failed_rerun_cannot_leave_passing_report() {
    let stage = tempfile::tempdir().unwrap();
    let config = config();
    let evidence = stage.path().join("report.json");
    let mut old = common::report(&config);
    gigastt_asr_tools::quality::check(&config, &mut old).unwrap();
    fs::write(&evidence, old.to_string()).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_asr-performance"))
        .args(["--base", "not a valid revision", "--output"])
        .arg(stage.path())
        .output()
        .unwrap();
    assert!(!result.status.success());
    let mut data = gigastt_asr_tools::read_json(&evidence).unwrap();
    assert!(gigastt_asr_tools::quality::check(&config, &mut data).is_err());
}

#[cfg(unix)]
#[test]
fn test_package_uri_matches_python_pathlib() {
    assert_eq!(
        build::file_uri(std::path::Path::new("/tmp/path #/файл~.rs")).unwrap(),
        "file:///tmp/path%20%23/%D1%84%D0%B0%D0%B9%D0%BB~.rs"
    );
}

#[cfg(unix)]
#[test]
fn test_parallel_failure_retains_both_logs_before_worktree_cleanup() {
    let f = GitFixture::new();
    let stage = tempfile::tempdir().unwrap();
    let sides = gigastt_asr_tools::SIDES;
    let paths = sides.map(|side| stage.path().join(side));
    let failure = with_worktrees(&f.root, |trees| {
        for tree in &paths {
            trees.add(tree, &f.revision)?;
            build::install_probe(&f.root, tree, &f.revision, b"test probe")?;
        }
        gigastt_revision_tools::pair::parallel(|index| {
            let side = sides[index];
            let mut child = Command::new("sh");
            child.current_dir(&paths[index]).args([
                "-c",
                "echo \"$0\"; cat crates/gigastt-core/tests/asr_revision_probe.rs >&2; test \"$0\" = base",
                side,
            ]);
            commands::logged(
                &mut child,
                &stage.path().join(format!("{side}-build.jsonl")),
                &stage.path().join(format!("{side}-build.stderr")),
                Duration::from_secs(10),
            )
        })
    });
    assert!(failure.unwrap_err().to_string().contains("candidate"));
    for (tree, side) in paths.iter().zip(sides) {
        assert!(!tree.exists());
        let log = stage.path().join(format!("{side}-build.jsonl"));
        let errors = stage.path().join(format!("{side}-build.stderr"));
        assert_eq!(fs::read_to_string(log).unwrap().trim(), side);
        assert_eq!(fs::read_to_string(errors).unwrap(), "test probe");
    }
}
