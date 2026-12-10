//! Qualified Linux single-process measurement driver.
use crate::{
    identity::file_record,
    paired::{self, Block, Row, Sample},
};
use anyhow::{Context, Result, ensure};
use clap::Args;
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    fs::{self, File, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};

mod library;
use library::Library;

#[derive(Args)]
pub struct DriverArgs {
    #[arg(long)]
    pub base: PathBuf,
    #[arg(long)]
    pub duplicate: PathBuf,
    #[arg(long)]
    pub candidate: PathBuf,
    #[arg(long)]
    pub base_sha: String,
    #[arg(long)]
    pub candidate_sha: String,
    #[arg(long)]
    pub output: PathBuf,
    #[arg(long)]
    pub verification_output: PathBuf,
    #[arg(long)]
    pub verify_only: bool,
}

fn verify_snapshot(libs: &[Library; 3]) -> Result<Vec<Value>> {
    let mut rows = Vec::new();
    for (role, lib) in ["base", "duplicate", "candidate"].into_iter().zip(libs) {
        let mut row = file_record(&lib.path)?;
        row["role"] = json!(role);
        row["address"] = json!(lib.address);
        row["outputs"] = lib.verify()?;
        rows.push(row);
    }
    Ok(rows)
}

fn independent(libs: &[Library; 3]) -> Result<()> {
    let mut addresses = BTreeSet::new();
    let mut identities = BTreeSet::new();
    for lib in libs {
        let file = file_record(&lib.path)?;
        let device = file["device"].as_u64().context("missing device")?;
        let inode = file["inode"].as_u64().context("missing inode")?;
        ensure!(
            addresses.insert(lib.address) && identities.insert((device, inode)),
            "three independently mapped module instances required"
        );
    }
    Ok(())
}

fn write_verification(path: &Path, receipt: &Value) -> Result<()> {
    let temp = path.with_extension("tmp");
    let mut stream = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&temp)?;
    serde_json::to_writer_pretty(&mut stream, receipt)?;
    stream.write_all(b"\n")?;
    drop(stream);
    fs::rename(temp, path)?;
    Ok(())
}

fn thread_ns() -> Result<u64> {
    let time = nix::time::clock_gettime(nix::time::ClockId::CLOCK_THREAD_CPUTIME_ID)?;
    let seconds = u64::try_from(time.tv_sec())?;
    let nanos = u64::try_from(time.tv_nsec())?;
    seconds
        .checked_mul(1_000_000_000)
        .and_then(|value| value.checked_add(nanos))
        .context("thread clock overflow")
}

fn sample(lib: &Library, block: &Block, label: u8, extra: u32) -> Result<Sample> {
    let (expected, internal) = paired::expected_counts(block, label)?;
    let batches = paired::batch(block.length)?;
    let wall_start = Instant::now();
    let thread_start = thread_ns()?;
    let actual = lib.run(block.length, batches, extra);
    let thread_end = thread_ns()?;
    let wall_ns = u64::try_from(wall_start.elapsed().as_nanos())?;
    ensure!(
        u64::try_from(actual)? == expected,
        "unexpected number of actual decode calls"
    );
    let thread_ns = thread_end
        .checked_sub(thread_start)
        .context("thread clock reversed")?;
    Ok(Sample {
        wall_ns,
        thread_ns,
        decode_calls: expected,
        internal_work_calls: internal,
    })
}

fn sample_block(libs: &[Library; 3], block: &Block) -> Result<Row> {
    let mut samples = Vec::with_capacity(4);
    for label in block.labels.bytes() {
        let perturbed = paired::arm_is_perturbed(label, block.direction)?;
        let library = if !perturbed {
            &libs[0]
        } else {
            match block.contrast {
                "duplicate" => &libs[1],
                "revision" => &libs[2],
                _ => &libs[0],
            }
        };
        let extra = if perturbed {
            paired::extra_every(block.contrast)?
        } else {
            0
        };
        samples.push(sample(library, block, label, extra)?);
    }
    Ok(Row {
        block: block.block,
        contrast: block.contrast.to_owned(),
        direction: block.direction.to_owned(),
        length: block.length,
        labels: block.labels.to_owned(),
        samples,
    })
}

fn allowed_cpus() -> Result<Vec<usize>> {
    use nix::{
        sched::{CpuSet, sched_getaffinity},
        unistd::Pid,
    };
    let mask = sched_getaffinity(Pid::from_raw(0))?;
    let mut allowed = Vec::new();
    for cpu in 0..CpuSet::count() {
        if mask.is_set(cpu)? {
            allowed.push(cpu);
        }
    }
    Ok(allowed)
}

fn pin(cpu: usize) -> Result<()> {
    use nix::{
        sched::{CpuSet, sched_setaffinity},
        unistd::Pid,
    };
    let mut set = CpuSet::new();
    set.set(cpu)?;
    sched_setaffinity(Pid::from_raw(0), &set)?;
    ensure!(allowed_cpus()? == [cpu], "CPU affinity pin failed");
    Ok(())
}

fn write_row(output: &mut File, value: &impl serde::Serialize) -> Result<()> {
    serde_json::to_writer(&mut *output, value)?;
    output.write_all(b"\n")?;
    output.flush()?;
    Ok(())
}

fn warmup(libs: &[Library; 3]) -> Result<()> {
    for lib in libs {
        for length in paired::LENGTHS {
            let batches = paired::batch(length)?;
            for _ in 0..2 {
                ensure!(
                    lib.run(length, batches, 0) == batches as i32,
                    "warmup call mismatch"
                );
            }
        }
    }
    Ok(())
}

fn timed(args: &DriverArgs, libs: &[Library; 3], receipt: &mut Value) -> Result<()> {
    let allowed = allowed_cpus()?;
    let cpu = *allowed.first().context("no allowed CPU")?;
    pin(cpu)?;
    let mut output = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&args.output)?;
    let addresses = libs.each_ref().map(|lib| lib.address);
    let header = json!({"protocol":paired::PROTOCOL,"blocks_per_cell":paired::BLOCKS,"vm_slot":0,
        "cpu":cpu,"allowed_cpus":allowed,"library_addresses":addresses,"base_sha":args.base_sha,
        "candidate_sha":args.candidate_sha});
    write_row(&mut output, &header)?;
    warmup(libs)?;
    let mut rows = Vec::new();
    for block in paired::planned_blocks(0)? {
        let row = sample_block(libs, &block)?;
        write_row(&mut output, &row)?;
        rows.push(row);
    }
    ensure!(allowed_cpus()? == [cpu], "affinity changed");
    receipt["after"] = json!(verify_snapshot(libs)?);
    write_verification(&args.verification_output, receipt)?;
    write_row(&mut output, &paired::assess(0, &rows)?)
}

pub fn run(args: DriverArgs) -> Result<()> {
    let libs = [
        Library::open(&args.base, &args.base_sha)?,
        Library::open(&args.duplicate, &args.base_sha)?,
        Library::open(&args.candidate, &args.candidate_sha)?,
    ];
    independent(&libs)?;
    ensure!(
        !args.verification_output.exists(),
        "verification receipt collision"
    );
    let mode = if args.verify_only {
        "verify-only"
    } else {
        "timed"
    };
    let mut receipt =
        json!({"vm_slot":0,"mode":mode,"before":verify_snapshot(&libs)?,"after":null});
    write_verification(&args.verification_output, &receipt)?;
    if args.verify_only {
        return Ok(());
    }
    timed(&args, &libs, &mut receipt)
}
