//! CLI output and recording match the original fail-closed physical identity lane.

use clap::{Parser, ValueEnum};
use gigastt_identity_tools::{
    Result, Role,
    commands::{Context, python_json},
    hex_sha,
    receipt::{Evidence, receipt, verify_asr_measurement},
    require,
    search::check,
    software::software_identity,
};
use std::{
    env,
    fs::{self, OpenOptions},
    io::{self, ErrorKind, Write},
    path::Path,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Mode {
    Check,
    Record,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Force {
    True,
    False,
}

#[derive(Parser)]
struct Args {
    mode: Mode,
    role: Role,
    #[arg(long, default_value = "")]
    base: String,
    #[arg(long, default_value = "false")]
    force: Force,
}

fn unlink(path: &Path) -> Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

fn record(context: &Context, args: &Args, destination: &Path) -> Result<()> {
    let head = context.env("GITHUB_SHA")?;
    require(
        context.git(&["rev-parse", "HEAD"])? == head,
        "physical checkout differs",
    )?;
    require(
        context
            .git(&["status", "--porcelain", "--untracked-files=normal"])?
            .is_empty(),
        "checkout not clean",
    )?;
    require(
        hex_sha(&args.base, 40) && args.base != head,
        "physical baseline invalid",
    )?;
    context.git(&["merge-base", "--is-ancestor", &args.base, head])?;
    if let Some(selected) = args.role.asr_head() {
        let path = context.root.join("target/asr-revisions/report.json");
        let report = serde_json::from_slice(&fs::read(path)?)?;
        verify_asr_measurement(&report, selected, &args.base, head)?;
    }
    let software = software_identity(context, args.role, true)?;
    let evidence = Evidence {
        head: head.to_owned(),
        base: args.base.clone(),
        run: context.env("GITHUB_RUN_ID")?.parse()?,
        attempt: context.env("GITHUB_RUN_ATTEMPT")?.parse()?,
    };
    let value = receipt(context, args.role, &evidence, software)?;
    fs::create_dir_all(
        destination
            .parent()
            .ok_or_else(gigastt_identity_tools::missing)?,
    )?;
    fs::write(destination, format!("{}\n", python_json(&value, false)?))?;
    println!("Recorded physical performance identity for {}.", args.role);
    Ok(())
}

fn run(args: &Args) -> Result<()> {
    let destination = Path::new("target/performance-identity").join(format!("{}.json", args.role));
    unlink(&destination)?;
    let context = Context::current()?;
    let head = args.role.asr_head();
    if head.is_some()
        || context.environment.contains_key("ASR_HEAD")
        || context.environment.contains_key("ASR_ROLE")
    {
        require(
            Some(context.env("ASR_HEAD")?) == head
                && context.env("ASR_ROLE")? == args.role.to_string(),
            "ASR worker and receipt role differ",
        )?;
    }
    match args.mode {
        Mode::Check => check(&context, args.role, &args.base, args.force == Force::True),
        Mode::Record => record(&context, args, &destination),
    }
}

fn main() -> io::Result<()> {
    let args = Args::parse();
    let result = run(&args);
    if let Err(error) = &result {
        println!("Performance identity unavailable ({error}); physical result required.");
    }
    if args.mode == Mode::Check {
        let output = env::var_os("GITHUB_OUTPUT")
            .ok_or_else(|| io::Error::other("missing GITHUB_OUTPUT"))?;
        let mut file = OpenOptions::new().create(true).append(true).open(output)?;
        writeln!(file, "reused={}", result.is_ok())?;
    }
    Ok(())
}
