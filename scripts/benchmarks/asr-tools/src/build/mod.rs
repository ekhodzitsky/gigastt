//! Install and attest exactly one dedicated probe in each immutable clean checkout.

mod artifact;
pub use artifact::{dedicated_executable, file_uri};

use crate::{Config, PROBE, TEST, commands, digest, hex_sha, resolve_path};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    process::Command,
    time::Duration,
};

fn git_checkout(root: &Path, tree: &Path, args: &[&str]) -> Result<String> {
    let location = tree.to_str().context("non-UTF8 checkout")?;
    let mut command = vec!["git", "-C", location];
    command.extend_from_slice(args);
    let result = commands::command(root, &command)?;
    Ok(String::from_utf8(result.stdout)?)
}

/// Add the identical harness only in the exact clean detached worktree.
pub fn install_probe(root: &Path, tree: &Path, revision: &str, harness: &[u8]) -> Result<()> {
    let tree = tree.canonicalize()?;
    ensure!(
        git_checkout(root, &tree, &["rev-parse", "HEAD"])?.trim() == revision
            && git_checkout(
                root,
                &tree,
                &["status", "--porcelain", "--untracked-files=all"]
            )?
            .is_empty(),
        "unexpected ASR source checkout"
    );
    let probe = tree.join(PROBE);
    let parent = probe.parent().context("missing ASR probe parent")?;
    ensure!(
        parent.is_dir() && parent.canonicalize()? == parent,
        "unexpected ASR probe parent"
    );
    let mut stream = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&probe)?;
    stream.write_all(harness)?;
    drop(stream);
    let status = git_checkout(
        root,
        &tree,
        &["status", "--porcelain", "--untracked-files=all"],
    )?;
    ensure!(
        fs::read(probe)? == harness
            && status.lines().collect::<Vec<_>>() == [format!("?? {PROBE}")],
        "unexpected ASR source overlay"
    );
    Ok(())
}

pub struct RoleBuild {
    pub target: PathBuf,
    pub command: Vec<String>,
}

fn build_target(tree: &Path, target_dir: &Path, side: &str, revision: &str) -> Result<PathBuf> {
    ensure!(
        ["base", "candidate"].contains(&side) && hex_sha(revision, 40),
        "invalid ASR build role/revision"
    );
    let target = match gigastt_revision_tools::runner::reserve(side, revision)? {
        Some(path) => path,
        None => resolve_path(target_dir)?
            .join("asr-builds")
            .join(side)
            .join(revision),
    };
    ensure!(
        resolve_path(&target)? == target && !target.starts_with(tree.canonicalize()?),
        "ASR build target is not isolated"
    );
    Ok(target)
}

/// Keep build outputs isolated by immutable revision and role.
pub fn build_role_args(
    tree: &Path,
    target_dir: &Path,
    side: &str,
    revision: &str,
) -> Result<RoleBuild> {
    let target = build_target(tree, target_dir, side, revision)?;
    let manifest = tree.join("Cargo.toml");
    let command = [
        "cargo",
        "test",
        "--manifest-path",
        manifest.to_str().context("non-UTF8 manifest")?,
        "--target-dir",
        target.to_str().context("non-UTF8 target")?,
        "-p",
        "gigastt-core",
        "--release",
        "--locked",
        "--test",
        "asr_revision_probe",
        "--no-run",
        "--message-format=json",
    ]
    .iter()
    .map(|arg| (*arg).to_owned())
    .collect();
    Ok(RoleBuild { target, command })
}

/// Require that the linked executable discovers exactly the dedicated test.
pub fn check_listing(output: &str) -> Result<()> {
    let lines = output
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>();
    ensure!(
        lines == [format!("{TEST}: test"), "1 test, 0 benchmarks".to_owned()],
        "ASR dedicated probe not uniquely discovered"
    );
    Ok(())
}

/// Require one successful physical invocation, not a filtered zero-test execution.
pub fn check_invocation(output: &str) -> Result<()> {
    ensure!(
        output.matches(&format!("test {TEST} ... ok")).count() == 1
            && output
                .matches("test result: ok. 1 passed; 0 failed; 0 ignored;")
                .count()
                == 1,
        "ASR dedicated probe did not execute exactly one passing test"
    );
    Ok(())
}

pub fn build_artifacts(log: &Path) -> Result<Vec<Value>> {
    fs::read_to_string(log)?
        .lines()
        .filter(|line| line.starts_with('{'))
        .map(|line| Ok(serde_json::from_str(line)?))
        .collect()
}

pub struct BuildRequest<'a> {
    pub config: &'a Config,
    pub tree: &'a Path,
    pub target_dir: &'a Path,
    pub output: &'a Path,
    pub temporary: &'a Path,
    pub side: &'a str,
    pub revision: &'a str,
    pub harness_sha: &'a str,
}

pub struct Built {
    pub binary: PathBuf,
    pub original: PathBuf,
    pub hash: String,
    pub receipt: Value,
}

impl BuildRequest<'_> {
    fn copy_and_list(&self, executable: &Path) -> Result<(PathBuf, String)> {
        let binary = self.temporary.join(format!("{}-probe", self.side));
        fs::copy(executable, &binary)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&binary, fs::Permissions::from_mode(0o700))?;
        }
        let binary_hash = digest(&binary)?;
        ensure!(
            digest(executable)? == binary_hash
                && digest(&self.tree.join(PROBE))? == self.harness_sha,
            "ASR executable or probe changed during build"
        );
        let args = [
            binary.to_str().context("invalid probe path")?,
            TEST,
            "--ignored",
            "--exact",
            "--list",
        ];
        let listing = commands::command(&self.config.root, &args)?;
        fs::write(
            self.output.join(format!("{}-list.log", self.side)),
            commands::combined(&listing)?,
        )?;
        check_listing(&String::from_utf8(listing.stdout)?)?;
        Ok((binary, binary_hash))
    }

    /// Build from the detached revision's own cwd/config and record exact compiler artifacts.
    pub fn build(&self) -> Result<Built> {
        let role = build_role_args(self.tree, self.target_dir, self.side, self.revision)?;
        let build_log = self.output.join(format!("{}-build.jsonl", self.side));
        let errors = self.output.join(format!("{}-build.stderr", self.side));
        let mut command = Command::new("cargo");
        command.current_dir(self.tree).args(&role.command[1..]);
        commands::logged(&mut command, &build_log, &errors, Duration::from_secs(1800))?;
        if let Some(expected) = gigastt_revision_tools::runner::expected(self.side, self.revision)?
        {
            ensure!(expected == role.target, "ASR build target changed");
        }
        let artifacts = build_artifacts(&build_log)?;
        let original = dedicated_executable(&artifacts, self.tree, &role.target)?;
        let (binary, hash) = self.copy_and_list(&original)?;
        let tree = git_checkout(&self.config.root, self.tree, &["rev-parse", "HEAD^{tree}"])?
            .trim()
            .to_owned();
        let receipt = json!({"revision":self.revision,"tree":tree,"target":"asr_revision_probe",
            "command":role.command,"build_jsonl_sha256":digest(&build_log)?,"binary_sha256":hash});
        Ok(Built {
            binary,
            original,
            hash,
            receipt,
        })
    }
}
