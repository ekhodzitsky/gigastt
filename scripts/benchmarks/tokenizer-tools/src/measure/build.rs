//! Scoped overlay ownership, timed builds and exact artifact receipts.
use crate::resources::guard::ResourceGuard;
use crate::{
    EXAMPLE, MANIFEST, OVERLAY, absolute, command, digest,
    identity::{
        Overlay, Repository, build_command, cargo_artifact, compiler_identity, copy_directory,
        file_record, native_dependencies, status,
    },
    sha,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::os::unix::process::CommandExt;
use std::{
    fs::{self, File, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    process::{Child, Command},
    sync::Mutex,
    thread,
    time::Duration,
};
use wait_timeout::ChildExt;

pub struct Role<'a> {
    pub name: &'a str,
    pub source: &'a Path,
    pub revision: &'a str,
    pub target: &'a Path,
    pub output: &'a Path,
}

pub struct BuildEnv<'a> {
    pub repository: &'a Repository<'a>,
    pub wrapper: &'a [u8],
    pub compiler: &'a Value,
    pub runner: &'a Value,
}

struct Applied<'a> {
    overlay: Overlay<'a>,
    created: bool,
    appended: bool,
}

impl Applied<'_> {
    fn apply(&mut self) -> Result<()> {
        let example = self.overlay.source.join(EXAMPLE);
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(example)?;
        self.created = true;
        file.write_all(self.overlay.wrapper)?;
        let mut manifest = OpenOptions::new()
            .append(true)
            .open(self.overlay.source.join(MANIFEST))?;
        manifest.write_all(OVERLAY)?;
        self.appended = true;
        Ok(())
    }

    fn restore(&self, receipt: &Path) -> Result<()> {
        let source = self.overlay.source;
        if self.appended {
            let manifest = source.join(MANIFEST);
            ensure!(
                fs::read(&manifest)? == self.overlay.appended(),
                "cannot safely restore changed tokenizer manifest"
            );
            fs::write(manifest, &self.overlay.original)?;
        }
        if self.created {
            let example = source.join(EXAMPLE);
            ensure!(
                fs::read(&example)? == self.overlay.wrapper,
                "cannot safely restore changed tokenizer wrapper"
            );
            fs::remove_file(example)?;
        }
        let raw = status(source)?;
        fs::write(receipt, &raw)?;
        ensure!(raw.is_empty(), "tokenizer source not restored cleanly");
        Ok(())
    }
}

struct Locations {
    built: PathBuf,
    copies: PathBuf,
}

fn locations(role: &Role<'_>, runner: &Value) -> Result<Locations> {
    let manifest = role.source.join(MANIFEST);
    let example = role.source.join(EXAMPLE);
    let parent = example.parent().context("missing example parent")?;
    let copies = copy_directory(role.target, runner)?;
    ensure!(
        !manifest.is_symlink()
            && parent.canonicalize()? == parent
            && !example.exists()
            && !example.is_symlink()
            && !copies.exists()
            && !copies.is_symlink(),
        "tokenizer overlay or run-scoped copy collision"
    );
    let built = role
        .target
        .join("release/examples/libtokenizer_crossover.so");
    ensure!(
        !built.is_symlink() && absolute(&built)? == built,
        "nonregular prior Cargo tokenizer output"
    );
    Ok(Locations { built, copies })
}

fn locations_after_overlay(role: &Role<'_>, runner: &Value) -> Result<Locations> {
    let built = role
        .target
        .join("release/examples/libtokenizer_crossover.so");
    let copies = copy_directory(role.target, runner)?;
    ensure!(
        !built.is_symlink()
            && absolute(&built)? == built
            && !copies.exists()
            && !copies.is_symlink(),
        "tokenizer output path changed before build"
    );
    Ok(Locations { built, copies })
}

fn check_metadata(source: &Path) -> Result<()> {
    let result = Command::new("cargo")
        .current_dir(source)
        .args(["metadata", "--locked", "--no-deps", "--format-version", "1"])
        .output()?;
    ensure!(result.status.success(), "tokenizer Cargo metadata failed");
    let metadata: Value = serde_json::from_slice(&result.stdout)?;
    let packages = crate::array(&metadata["packages"], "cargo packages")?;
    let package = packages
        .iter()
        .find(|row| row["name"] == "gigastt-core")
        .context("missing core package")?;
    let targets = crate::array(&package["targets"], "cargo targets")?;
    let target = targets
        .iter()
        .find(|row| row["name"] == "tokenizer_crossover")
        .context("missing crossover example")?;
    ensure!(
        target["crate_types"] == json!(["cdylib"])
            && target["required-features"] == json!(["__internals"]),
        "wrong tokenizer Cargo example contract"
    );
    Ok(())
}

fn terminate(child: &mut Child) -> Result<()> {
    use nix::{
        sys::signal::{Signal, killpg},
        unistd::Pid,
    };
    if child.try_wait()?.is_some() {
        return Ok(());
    }
    let pid = Pid::from_raw(i32::try_from(child.id())?);
    // Signal the isolated process group, then reap the Cargo parent.
    if let Err(error) = killpg(pid, Signal::SIGTERM) {
        ensure!(
            error == nix::errno::Errno::ESRCH,
            "cannot terminate tokenizer child group: {error}"
        );
    }
    if child.wait_timeout(Duration::from_secs(10))?.is_none() {
        if let Err(error) = killpg(pid, Signal::SIGKILL) {
            ensure!(
                error == nix::errno::Errno::ESRCH,
                "cannot kill tokenizer child group: {error}"
            );
        }
        child.wait()?;
    }
    Ok(())
}

fn guarded_build(
    role: &Role<'_>,
    args: &[String],
    guard: &Mutex<&mut ResourceGuard>,
    overlay: &Overlay<'_>,
) -> Result<()> {
    let mut child = Command::new("cargo")
        .args(&args[1..])
        .current_dir(role.source)
        .env("CARGO_INCREMENTAL", "0")
        .stdout(File::create(
            role.output.join(format!("{}-build.jsonl", role.name)),
        )?)
        .stderr(File::create(
            role.output.join(format!("{}-build.log", role.name)),
        )?)
        .process_group(0)
        .spawn()?;
    let result = (|| -> Result<()> {
        loop {
            if let Some(status) = child.try_wait()? {
                ensure!(status.success(), "{} tokenizer build failed", role.name);
                return Ok(());
            }
            super::cancel::check()?;
            guard
                .lock()
                .map_err(|_| anyhow::anyhow!("resource guard poisoned"))?
                .check()?;
            thread::sleep(Duration::from_secs(2));
        }
    })();
    let terminated = terminate(&mut child);
    overlay.checked(&role.output.join(format!("{}-status-after.nul", role.name)))?;
    terminated?;
    result
}

fn artifact_receipt(
    role: &Role<'_>,
    locations: &Locations,
    args: &[String],
    identity: &Value,
) -> Result<Value> {
    ensure!(
        locations.built.is_file() && !locations.built.is_symlink(),
        "missing actual tokenizer shared-object artifact"
    );
    let artifact = cargo_artifact(
        &role.output.join(format!("{}-build.jsonl", role.name)),
        role.source,
        &locations.built,
    )?;
    fs::create_dir_all(locations.copies.parent().context("copy parent")?)?;
    fs::create_dir(&locations.copies)?;
    let library = locations.copies.join(format!("{}.so", role.name));
    // Scoped directory creation guarantees this destination cannot overwrite an old artifact.
    fs::copy(&locations.built, &library)?;
    ensure!(
        sha(&locations.built)? == sha(&library)?,
        "tokenizer library copy mismatch"
    );
    let (ldd, hashes) = native_dependencies(&library)?;
    let path = library.to_str().context("non-UTF8 library path")?;
    fs::write(
        role.output.join(format!("{}-elf.txt", role.name)),
        format!("{}\n", command(&["readelf", "-h", "-d", path])?),
    )?;
    let mut receipt = identity.clone();
    let fields = json!({"source_dir":role.source,"target_dir":role.target,"command":args,
        "cargo_artifact":artifact,"built":file_record(&locations.built)?,"library":file_record(&library)?,
        "dynamic_dependencies":ldd,"dynamic_sha256":hashes});
    for (key, value) in fields.as_object().context("artifact receipt")? {
        receipt[key] = value.clone();
    }
    Ok(receipt)
}

fn build_applied(
    role: &Role<'_>,
    env: &BuildEnv<'_>,
    guard: &Mutex<&mut ResourceGuard>,
    applied: &Applied<'_>,
) -> Result<Value> {
    let locations = locations_after_overlay(role, env.runner)?;
    let overlay = &applied.overlay;
    overlay.checked(&role.output.join(format!("{}-status-before.nul", role.name)))?;
    check_metadata(role.source)?;
    let command = build_command(role.source, role.target)?;
    guarded_build(role, &command, guard, overlay)?;
    ensure!(
        compiler_identity()? == *env.compiler,
        "tokenizer compiler changed between builds"
    );
    let mut receipt = artifact_receipt(role, &locations, &command, overlay.identity)?;
    receipt["overlay_manifest_sha256"] = json!(digest(&overlay.appended()));
    receipt["wrapper_sha256"] = json!(digest(env.wrapper));
    Ok(receipt)
}

pub fn build_library(
    role: &Role<'_>,
    env: &BuildEnv<'_>,
    guard: &Mutex<&mut ResourceGuard>,
) -> Result<Value> {
    let identity = env
        .repository
        .validate_owned_source(role.source, role.revision)?;
    locations(role, env.runner)?;
    let original = fs::read(role.source.join(MANIFEST))?;
    let overlay = Overlay {
        source: role.source,
        original,
        wrapper: env.wrapper,
        identity: &identity,
    };
    let mut applied = Applied {
        overlay,
        created: false,
        appended: false,
    };
    let result = applied
        .apply()
        .and_then(|()| build_applied(role, env, guard, &applied));
    applied.restore(
        &role
            .output
            .join(format!("{}-status-restored.nul", role.name)),
    )?;
    result
}
