//! Exercise the real release and binding packaging steps with fixture artifacts.

#[path = "workflows/archives.rs"]
mod archives;
#[path = "workflows/bindings.rs"]
mod bindings;
mod common;
#[path = "workflows/docker.rs"]
mod docker;
#[path = "workflows/docker_cache.rs"]
mod docker_cache;
#[path = "workflows/node.rs"]
mod node;

use common::{Fixture, PAYLOAD, original_digest};
use flate2::read::GzDecoder;
use gigastt_notice_tools::repository_root;
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
    process::{Command, Output},
};

fn copy_tree(source: &Path, destination: &Path) {
    fs::create_dir_all(destination).unwrap();
    for entry in fs::read_dir(source).unwrap() {
        let entry = entry.unwrap();
        if entry.file_name() == "target" {
            continue;
        }
        let target = destination.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_tree(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), target).unwrap();
        }
    }
}

fn workflow_fixture() -> Fixture {
    // Cargo locks the shared build directory. Each workflow mutates only its own checkout.
    let fixture = Fixture::new();
    let root = repository_root();
    copy_tree(&root.join("packaging"), &fixture.root.join("packaging"));
    for name in ["LICENSE", "NOTICE", "README.md", "CHANGELOG.md"] {
        fs::copy(root.join(name), fixture.root.join(name)).unwrap();
    }
    let scripts = fixture.root.join("scripts");
    fs::create_dir_all(scripts.join("packaging/notice-tools")).unwrap();
    for name in ["Cargo.toml", "Cargo.lock", "clippy.toml"] {
        fs::copy(
            root.join("scripts/packaging/notice-tools").join(name),
            scripts.join("packaging/notice-tools").join(name),
        )
        .unwrap();
    }
    copy_tree(
        &root.join("scripts/packaging/notice-tools/src"),
        &scripts.join("packaging/notice-tools/src"),
    );
    fs::copy(
        root.join("scripts/packaging/build_offline_bundle.sh"),
        scripts.join("packaging/build_offline_bundle.sh"),
    )
    .unwrap();
    fixture
}

fn shell(root: &Path) -> Command {
    let mut command = Command::new("bash");
    // Use the invoking Cargo directly for the many nested, locked runs.
    let bin = Path::new(env!("CARGO")).parent().unwrap();
    let path = std::env::var_os("PATH").unwrap();
    let paths = std::iter::once(bin.to_owned()).chain(std::env::split_paths(&path));
    command
        .current_dir(root)
        .env("PATH", std::env::join_paths(paths).unwrap())
        .env(
            "CARGO_TARGET_DIR",
            repository_root().join("scripts/packaging/notice-tools/target/workflow-tests"),
        )
        .env("CARGO_NET_OFFLINE", "true")
        .env("CARGO_BUILD_JOBS", "1");
    command
}

fn workflow_step(workflow: &str, name: &str) -> String {
    let path = repository_root()
        .join(".github/workflows")
        .join(format!("{workflow}.yml"));
    let text = fs::read_to_string(path).unwrap();
    let step = text
        .split_once(&format!("      - name: {name}\n"))
        .unwrap()
        .1;
    let step = step.split("\n      - name:").next().unwrap();
    let run = step.split_once("        run: |\n").unwrap().1;
    run.lines()
        .map(|line| line.strip_prefix("          ").unwrap_or(line))
        .collect::<Vec<_>>()
        .join("\n")
}

fn run_workflow(root: &Path, script: &str, env: &[(&str, &str)]) -> Output {
    shell(root)
        .args(["-eu", "-c", script])
        .envs(env.iter().copied())
        .output()
        .unwrap()
}

fn assert_success(result: &Output) {
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
}

fn tar_files(path: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut tar = tar::Archive::new(GzDecoder::new(File::open(path).unwrap()));
    let mut files = BTreeMap::new();
    for entry in tar.entries().unwrap() {
        let mut entry = entry.unwrap();
        if !entry.header().entry_type().is_file() {
            continue;
        }
        let path = entry.path().unwrap().into_owned();
        let path = path.strip_prefix(".").unwrap_or(&path).to_path_buf();
        let mut bytes = Vec::new();
        entry.read_to_end(&mut bytes).unwrap();
        files.insert(path, bytes);
    }
    files
}

fn assert_tar_notices(path: &Path, prefix: &str) {
    let files = tar_files(path);
    for (name, expected) in PAYLOAD {
        let path = Path::new(prefix).join(name);
        assert_eq!(
            original_digest(&files[&path]),
            expected,
            "{}",
            path.display()
        );
    }
}

fn remove_notice_tools(root: &Path) {
    fs::remove_dir_all(root.join("scripts/packaging/notice-tools")).unwrap();
    for name in ["stage-opura-notices.py", "check-opura-zip-notices.py"] {
        let path = root.join("scripts").join(name);
        if path.exists() {
            fs::remove_file(path).unwrap();
        }
    }
}

fn invalid_source_checks(fixture: &Fixture, check: impl Fn() -> Output) {
    for (name, _) in PAYLOAD {
        let path = fixture.source(name);
        let original = fs::read(&path).unwrap();
        fs::write(&path, b"damaged").unwrap();
        assert!(!check().status.success(), "accepted damaged {name}");
        fs::remove_file(&path).unwrap();
        assert!(!check().status.success(), "accepted missing {name}");
        fs::write(path, original).unwrap();
    }
}

fn invalid_pin_checks(fixture: &Fixture, check: impl Fn() -> Output) {
    let lock = fixture.root.join("Cargo.lock");
    let original = fs::read_to_string(&lock).unwrap();
    for (package, version, title) in [
        ("opura", "0.2.14", "Opura"),
        ("syom", "0.10.3", "Syom"),
        ("unlace", "0.2.5", "Unlace"),
    ] {
        fs::write(
            &lock,
            original.replace(
                &format!("name = \"{package}\"\nversion = \"{version}\""),
                &format!("name = \"{package}\"\nversion = \"0.0.0\""),
            ),
        )
        .unwrap();
        let result = check();
        assert!(!result.status.success(), "accepted changed {package} pin");
        assert!(
            String::from_utf8_lossy(&result.stderr)
                .contains(&format!("{title} package pin differs"))
        );
    }
    fs::write(lock, original).unwrap();
}
