//! Hosted measurement phases, scoped artifacts and raw recomputation.
use super::{
    MeasureArgs,
    build::{BuildEnv, Role, build_library},
};
use crate::{
    ROLES, absolute,
    identity::{Repository, compiler_identity, file_record},
    receipts::{validate_outputs, validate_provenance, validate_session},
    resources::{MAX_SECONDS, SESSION_TIMEOUT, guard::ResourceGuard},
    sha, wrapper, write_json,
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::{
    fs::{self, OpenOptions},
    io,
    path::{Path, PathBuf},
    process::Command,
    time::{Duration, Instant},
};
use wait_timeout::ChildExt;

struct Measurement {
    revisions: [String; 2],
    output: PathBuf,
    sources: [PathBuf; 2],
    targets: [PathBuf; 2],
}

impl Measurement {
    fn prepare(repository: &Repository<'_>, args: MeasureArgs) -> Result<Self> {
        let revisions = [args.base, args.candidate];
        for revision in &revisions {
            repository.exact_revision(revision)?;
        }
        let output = if args.output.is_absolute() {
            absolute(&args.output)?
        } else {
            absolute(&std::env::current_dir()?.join(args.output))?
        };
        let sources = [
            args.base_source.canonicalize()?,
            args.candidate_source.canonicalize()?,
        ];
        let targets = [
            args.base_target.canonicalize()?,
            args.candidate_target.canonicalize()?,
        ];
        ensure!(
            sources[0] != sources[1] && targets[0] != targets[1],
            "tokenizer roles require separate source and Cargo target"
        );
        for (i, role) in ROLES.into_iter().enumerate() {
            ensure!(
                targets[i] == repository.expected_target(role, &revisions[i])?,
                "wrong tokenizer role-specific target"
            );
        }
        prepare_output(&output, &sources, &targets)?;
        Ok(Self {
            revisions,
            output,
            sources,
            targets,
        })
    }

    fn role(&self, index: usize) -> Role<'_> {
        Role {
            name: ROLES[index],
            source: &self.sources[index],
            revision: &self.revisions[index],
            target: &self.targets[index],
            output: &self.output,
        }
    }
}

fn prepare_output(output: &Path, sources: &[PathBuf; 2], targets: &[PathBuf; 2]) -> Result<()> {
    for path in sources.iter().chain(targets) {
        ensure!(
            !output.starts_with(path) && !path.starts_with(output),
            "tokenizer report overlaps role source or target"
        );
    }
    ensure!(
        !output.exists() || (output.is_dir() && fs::read_dir(output)?.next().is_none()),
        "tokenizer comparison requires empty output directory"
    );
    fs::create_dir_all(output)?;
    Ok(())
}

fn paired_builds(
    measurement: &Measurement,
    env: &BuildEnv<'_>,
    guard: &mut ResourceGuard,
) -> Result<Value> {
    // Both builds share one deadline and one disk budget. Only resource
    // sampling needs serialization. The timed driver starts after both joins.
    let shared = std::sync::Mutex::new(&mut *guard);
    let [base, candidate] = gigastt_revision_tools::pair::parallel(|index| {
        super::cancel::check()?;
        build_library(&measurement.role(index), env, &shared)
    })?;
    super::cancel::check()?;
    let provenance = json!({"base":base, "candidate":candidate});
    write_json(
        &measurement.output.join("build-provenance.json"),
        &provenance,
    )?;
    guard.check()?;
    ensure!(
        provenance["base"]["dynamic_sha256"] == provenance["candidate"]["dynamic_sha256"],
        "tokenizer native closure differs"
    );
    Ok(provenance)
}

fn duplicate(provenance: &Value, output: &Path) -> Result<[PathBuf; 3]> {
    let base = PathBuf::from(crate::string(
        &provenance["base"]["library"]["path"],
        "base library path",
    )?);
    let candidate = PathBuf::from(crate::string(
        &provenance["candidate"]["library"]["path"],
        "candidate library path",
    )?);
    let duplicate = base.with_file_name("duplicate.so");
    ensure!(
        !duplicate.exists() && !duplicate.is_symlink(),
        "tokenizer duplicate collision"
    );
    let mut input = fs::File::open(&base)?;
    let mut target = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&duplicate)?;
    io::copy(&mut input, &mut target)?;
    write_json(&output.join("duplicate.json"), &file_record(&duplicate)?)?;
    Ok([base, duplicate, candidate])
}

fn run_driver(output: &Path, paths: &[PathBuf; 3], remaining: f64) -> Result<()> {
    ensure!(
        remaining > 0.0,
        "tokenizer comparison resource guard exceeded"
    );
    let mut child = Command::new(std::env::current_exe()?)
        .arg("driver")
        .arg("--base")
        .arg(&paths[0])
        .arg("--duplicate")
        .arg(&paths[1])
        .arg("--candidate")
        .arg(&paths[2])
        .arg("--base-sha")
        .arg(sha(&paths[0])?)
        .arg("--candidate-sha")
        .arg(sha(&paths[2])?)
        .arg("--output")
        .arg(output.join("session.jsonl"))
        .arg("--verification-output")
        .arg(output.join("output-verification.json"))
        .spawn()?;
    let timeout = Duration::from_secs_f64(remaining.min(SESSION_TIMEOUT));
    let start = Instant::now();
    loop {
        let elapsed = start.elapsed();
        if elapsed >= timeout || super::cancel::check().is_err() {
            child.kill()?;
            child.wait()?;
            super::cancel::check()?;
            anyhow::bail!("tokenizer driver exceeded session deadline");
        }
        let wait = (timeout - elapsed).min(Duration::from_millis(100));
        if let Some(status) = child.wait_timeout(wait)? {
            ensure!(status.success(), "tokenizer driver failed");
            return Ok(());
        }
    }
}

fn timing<T>(
    path: &Path,
    phases: &mut Value,
    key: &str,
    operation: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let start = Instant::now();
    let result = operation();
    phases[key] = json!(start.elapsed().as_secs_f64());
    write_json(path, phases)?;
    result
}

fn measure_phases(
    measurement: &Measurement,
    env: &BuildEnv<'_>,
    guard: &mut ResourceGuard,
) -> Result<()> {
    let provenance = paired_builds(measurement, env, guard)?;
    super::cancel::check()?;
    let paths = duplicate(&provenance, &measurement.output)?;
    let phase_path = measurement.output.join("phase-timing.json");
    let mut phases = json!({});
    timing(&phase_path, &mut phases, "child_session_seconds", || {
        run_driver(
            &measurement.output,
            &paths,
            MAX_SECONDS - guard.start.elapsed().as_secs_f64(),
        )
    })?;
    guard.check()?;
    let paths = validate_provenance(
        env.repository,
        &measurement.output,
        measurement.revisions.each_ref().map(String::as_str),
        env.runner,
    )?;
    super::cancel::check()?;
    let addresses = validate_outputs(&measurement.output, &paths)?;
    let result = timing(
        &phase_path,
        &mut phases,
        "parent_raw_recompute_seconds",
        || validate_session(&measurement.output, &paths, &addresses),
    )?;
    guard.check()?;
    super::cancel::check()?;
    write_json(&measurement.output.join("assessment.json"), &result)
}

fn run_measurement(
    repository: &Repository<'_>,
    measurement: &Measurement,
    guard: &mut ResourceGuard,
) -> Result<()> {
    let runner = repository.runner_identity(&measurement.revisions[1])?;
    let compiler = compiler_identity()?;
    let wrapper = wrapper(repository.root)?;
    write_json(&measurement.output.join("runner.json"), &runner)?;
    write_json(&measurement.output.join("compiler.json"), &compiler)?;
    guard.check()?;
    let environment = BuildEnv {
        repository,
        wrapper: &wrapper,
        compiler: &compiler,
        runner: &runner,
    };
    measure_phases(measurement, &environment, guard)
}

pub fn measure(repository: &Repository<'_>, args: MeasureArgs) -> Result<()> {
    let measurement = Measurement::prepare(repository, args)?;
    let mut guard = ResourceGuard::new(measurement.output.clone(), measurement.targets.clone());
    let result = run_measurement(repository, &measurement, &mut guard);
    guard.terminal(result.as_ref().err().map(|error| format!("{error:#}")))?;
    result
}
