//! Immutable revisions, qualified compiler, exact overlay and artifact identities.
use crate::{
    BENCH, BENCH_SHA, EXAMPLE, EXPECTED_STATUS, MANIFEST, OVERLAY, TOKENIZER, absolute, command,
    digest, git_bytes, positive_digits, sha, string,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};

pub const TOOLCHAIN: &str = "1.100.1-x86_64-unknown-linux-gnu";
pub const RUSTC_COMMIT: &str = "20ddd01716a87c0fcf06ae4752d85a4abc15bcdf";
pub const RUSTC_VERSION: &str = "rustc 1.100.1 (20ddd0171 2026-11-25)";
pub const PINS: [(&str, &str); 6] = [
    ("manifest_sha256", MANIFEST),
    ("lock_sha256", "Cargo.lock"),
    ("tokenizer_sha256", TOKENIZER),
    ("bench_sha256", BENCH),
    ("workspace_manifest_sha256", "Cargo.toml"),
    ("toolchain_file_sha256", "rust-toolchain.toml"),
];

pub struct Repository<'a> {
    pub root: &'a Path,
    bench_sha: &'a str,
}

impl<'a> Repository<'a> {
    pub fn new(root: &'a Path) -> Self {
        Self {
            root,
            bench_sha: BENCH_SHA,
        }
    }

    #[cfg(test)]
    pub fn fixture(root: &'a Path, bench_sha: &'a str) -> Self {
        Self { root, bench_sha }
    }

    pub fn exact_revision(&self, revision: &str) -> Result<()> {
        ensure!(
            revision.len() == 40
                && revision
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
            "tokenizer comparison requires full exact revision SHAs"
        );
        let resolved =
            self.git_text(&["rev-parse", "--verify", &format!("{revision}^{{commit}}")])?;
        ensure!(resolved == revision, "tokenizer revision identity mismatch");
        Ok(())
    }

    fn git_text(&self, args: &[&str]) -> Result<String> {
        Ok(String::from_utf8(git_bytes(self.root, args)?)?
            .trim()
            .to_owned())
    }

    pub fn expected_target(&self, role: &str, revision: &str) -> Result<PathBuf> {
        if let Some(target) = gigastt_revision_tools::runner::expected(role, revision)? {
            return Ok(target);
        }
        absolute(
            &self
                .root
                .join("target/benchmark-builds")
                .join(role)
                .join(revision),
        )
    }

    pub fn from_revision(&self, revision: &str, relative: &str) -> Result<Vec<u8>> {
        git_bytes(self.root, &["show", &format!("{revision}:{relative}")])
    }

    pub fn source_identity(&self, revision: &str) -> Result<Value> {
        let tree = self.git_text(&["rev-parse", &format!("{revision}^{{tree}}")])?;
        let workspace = self.from_revision(revision, "Cargo.toml")?;
        validate_profile(&workspace)?;
        let mut pins = json!({"source_revision":revision,"source_tree":tree});
        for (key, path) in PINS {
            pins[key] = json!(digest(&self.from_revision(revision, path)?));
        }
        ensure!(
            pins["bench_sha256"] == self.bench_sha,
            "tokenizer benchmark workload differs from qualification"
        );
        Ok(pins)
    }

    pub fn runner_identity(&self, candidate: &str) -> Result<Value> {
        ensure!(
            std::env::var("GITHUB_ACTIONS").as_deref() == Ok("true"),
            "protected tokenizer measurements require a hosted CI runner"
        );
        let fields = [
            "RUNNER_NAME",
            "RUNNER_OS",
            "RUNNER_ARCH",
            "GITHUB_RUN_ID",
            "GITHUB_RUN_ATTEMPT",
            "GITHUB_JOB",
            "GITHUB_SHA",
        ];
        let mut runner = json!({});
        for key in fields {
            let value =
                std::env::var(key).with_context(|| format!("missing runner identity {key}"))?;
            ensure!(!value.is_empty(), "empty runner identity {key}");
            runner[key] = json!(value);
        }
        ensure!(
            runner["RUNNER_OS"] == "Linux"
                && runner["RUNNER_ARCH"] == "X64"
                && runner["GITHUB_SHA"] == candidate
                && positive_digits(string(&runner["GITHUB_RUN_ID"], "run ID")?)
                && positive_digits(string(&runner["GITHUB_RUN_ATTEMPT"], "run attempt")?)
                && self.git_text(&["rev-parse", "HEAD"])? == candidate,
            "unsupported or wrong tokenizer runner/revision identity"
        );
        Ok(runner)
    }

    pub fn validate_owned_source(&self, source: &Path, revision: &str) -> Result<Value> {
        let top = git_text_at(source, &["rev-parse", "--show-toplevel"])?;
        ensure!(
            !source.starts_with(self.root)
                && Path::new(&top).canonicalize()? == source
                && git_text_at(source, &["rev-parse", "HEAD"])? == revision
                && status(source)?.is_empty(),
            "tokenizer build requires an owned clean detached revision worktree"
        );
        let detached = crate::git_command(source)
            .args(["symbolic-ref", "-q", "HEAD"])
            .output()?;
        ensure!(
            detached.status.code() == Some(1),
            "tokenizer source must be detached"
        );
        let expected = self.source_identity(revision)?;
        check_source_bytes(source, &expected, false)?;
        Ok(expected)
    }
}

fn git_text_at(source: &Path, args: &[&str]) -> Result<String> {
    Ok(String::from_utf8(git_bytes(source, args)?)?
        .trim()
        .to_owned())
}

fn validate_profile(workspace: &[u8]) -> Result<()> {
    let manifest: toml::Value = toml::from_str(std::str::from_utf8(workspace)?)?;
    let profiles = manifest
        .get("profile")
        .context("missing tokenizer profile")?;
    let expected = toml::from_str::<toml::Value>("lto=true\ncodegen-units=1\nstrip=true\n")?;
    ensure!(
        profiles.get("release") == Some(&expected) && profiles.get("bench").is_none(),
        "tokenizer bench profile differs from qualification"
    );
    Ok(())
}

fn check_source_bytes(source: &Path, identity: &Value, overlay: bool) -> Result<()> {
    for (key, path) in PINS {
        if overlay && key == "manifest_sha256" {
            continue;
        }
        ensure!(
            identity[key] == sha(&source.join(path))?,
            "tokenizer source bytes differ from exact revision"
        );
    }
    Ok(())
}

pub fn status(source: &Path) -> Result<Vec<u8>> {
    git_bytes(
        source,
        &["status", "--porcelain=v1", "-z", "--untracked-files=all"],
    )
}

pub fn compiler_identity() -> Result<Value> {
    let toolchain = std::env::var("RUSTUP_TOOLCHAIN").ok();
    compiler_identity_with(toolchain.as_deref(), &command)
}

pub(crate) fn compiler_identity_with(
    toolchain: Option<&str>,
    query: &impl Fn(&[&str]) -> Result<String>,
) -> Result<Value> {
    ensure!(
        toolchain == Some(TOOLCHAIN),
        "missing exact qualified tokenizer toolchain override"
    );
    let active = query(&["rustup", "show", "active-toolchain"])?;
    let rustc = query(&["rustc", "-vV"])?;
    ensure!(
        active.split_whitespace().next() == Some(TOOLCHAIN)
            && query(&["rustc", "-V"])? == RUSTC_VERSION
            && rustc
                .lines()
                .any(|line| line == format!("commit-hash: {RUSTC_COMMIT}")),
        "tokenizer compiler differs from qualification"
    );
    let mut paths = json!({});
    for tool in ["rustc", "cargo"] {
        let path = PathBuf::from(query(&["rustup", "which", tool])?);
        let parent = path.parent().context("missing tool directory")?;
        ensure!(
            path.file_name() == Some(tool.as_ref())
                && parent.file_name() == Some("bin".as_ref())
                && parent.parent().and_then(Path::file_name) == Some(TOOLCHAIN.as_ref()),
            "wrong tokenizer toolchain executable path"
        );
        paths[tool] = json!(path);
    }
    Ok(json!({"active":active,"rustc":rustc,"cargo":query(&["cargo","-V"])?,"paths":paths}))
}

#[cfg(unix)]
pub fn file_record(path: &Path) -> Result<Value> {
    use std::os::unix::fs::MetadataExt;
    ensure!(
        !path.is_symlink() && path.is_file(),
        "missing or nonregular tokenizer artifact"
    );
    let path = path.canonicalize()?;
    let st = path.metadata()?;
    Ok(json!({"path":path,"sha256":sha(&path)?,"device":st.dev(),"inode":st.ino()}))
}

#[cfg(not(unix))]
pub fn file_record(_: &Path) -> Result<Value> {
    anyhow::bail!("tokenizer file identity requires Unix")
}

pub fn native_dependencies(path: &Path) -> Result<(String, Value)> {
    let path = path.to_str().context("non-UTF8 native library path")?;
    let ldd = command(&["ldd", path])?;
    ensure!(
        !ldd.contains("not found"),
        "missing native tokenizer dependency"
    );
    let mut hashes = json!({});
    for line in ldd.lines() {
        let parts = line.split_whitespace().collect::<Vec<_>>();
        let Some(first) = parts.first() else { continue };
        let filename = if parts.len() > 2 && parts[1] == "=>" {
            parts[2]
        } else {
            *first
        };
        if filename.starts_with('/') {
            hashes[filename] = json!(sha(Path::new(filename))?);
        }
    }
    ensure!(
        hashes.as_object().is_some_and(|m| !m.is_empty()),
        "missing native tokenizer closure"
    );
    Ok((ldd, hashes))
}

pub fn copy_directory(target: &Path, runner: &Value) -> Result<PathBuf> {
    let run = string(&runner["GITHUB_RUN_ID"], "run ID")?;
    let attempt = string(&runner["GITHUB_RUN_ATTEMPT"], "run attempt")?;
    ensure!(
        positive_digits(run) && positive_digits(attempt),
        "invalid tokenizer run scope"
    );
    let parent = target.join("tokenizer-comparison-libs");
    let copies = parent.join(format!("run-{run}-attempt-{attempt}"));
    ensure!(
        !parent.is_symlink()
            && !copies.is_symlink()
            && absolute(&copies)? == copies
            && copies.starts_with(target),
        "tokenizer copy path escaped its role target"
    );
    Ok(copies)
}

pub struct Overlay<'a> {
    pub source: &'a Path,
    pub original: Vec<u8>,
    pub wrapper: &'a [u8],
    pub identity: &'a Value,
}

impl Overlay<'_> {
    pub fn appended(&self) -> Vec<u8> {
        let mut bytes = self.original.clone();
        bytes.extend(OVERLAY);
        bytes
    }

    pub fn checked(&self, receipt: &Path) -> Result<()> {
        let raw = status(self.source)?;
        fs::write(receipt, &raw)?;
        ensure!(
            raw == EXPECTED_STATUS
                && fs::read(self.source.join(MANIFEST))? == self.appended()
                && fs::read(self.source.join(EXAMPLE))? == self.wrapper,
            "tokenizer overlay changed; raw status retained"
        );
        check_source_bytes(self.source, self.identity, true)
            .context("tokenizer overlay changed; raw status retained")
    }
}

pub fn cargo_artifact(log: &Path, source: &Path, built: &Path) -> Result<Value> {
    let rows = fs::read_to_string(log)?
        .lines()
        .filter(|line| !line.is_empty())
        .map(serde_json::from_str::<Value>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let finished: Vec<_> = rows
        .iter()
        .filter(|row| row["reason"] == "build-finished")
        .collect();
    let artifacts: Vec<_> = rows
        .iter()
        .filter(|row| {
            row["reason"] == "compiler-artifact" && row["target"]["name"] == "tokenizer_crossover"
        })
        .collect();
    ensure!(
        finished.len() == 1 && finished[0]["success"] == true && artifacts.len() == 1,
        "missing current tokenizer Cargo artifact or successful build record"
    );
    let entry = artifacts[0];
    let target = &entry["target"];
    ensure!(
        entry["manifest_path"] == json!(source.join(MANIFEST))
            && target["src_path"] == json!(source.join(EXAMPLE))
            && target["kind"] == json!(["example"])
            && target["crate_types"] == json!(["cdylib"])
            && target["required-features"] == json!(["__internals"])
            && entry["filenames"] == json!([built])
            && entry["features"]
                .as_array()
                .is_some_and(|items| items.iter().any(|item| item == "__internals"))
            && entry["fresh"].is_boolean()
            && entry["profile"]["opt_level"] == "3"
            && entry["profile"]["debug_assertions"] == false,
        "wrong tokenizer Cargo artifact identity"
    );
    Ok(entry.clone())
}

pub fn build_command(source: &Path, target: &Path) -> Result<Vec<String>> {
    let args = [
        "cargo",
        "build",
        "--locked",
        "--profile",
        "bench",
        "-p",
        "gigastt-core",
        "--features",
        "__internals",
        "--example",
        "tokenizer_crossover",
        "--manifest-path",
    ];
    let mut command = args.map(str::to_owned).to_vec();
    command.push(
        source
            .join("Cargo.toml")
            .to_str()
            .context("non-UTF8 manifest path")?
            .to_owned(),
    );
    command.extend([
        "--target-dir".to_owned(),
        target.to_str().context("non-UTF8 target")?.to_owned(),
        "--message-format=json".to_owned(),
    ]);
    Ok(command)
}
