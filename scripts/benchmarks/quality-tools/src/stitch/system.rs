//! Linux-only resource measurements and physical core affinity.
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fs, process::Command};

#[cfg(target_os = "linux")]
pub fn affinity(cpus: &str) -> Result<Vec<usize>> {
    use nix::{
        sched::{CpuSet, sched_getaffinity, sched_setaffinity},
        unistd::Pid,
    };
    use std::collections::BTreeSet;
    let cpus = cpus
        .split(',')
        .map(str::parse)
        .collect::<std::result::Result<BTreeSet<usize>, _>>()?;
    ensure!(cpus.len() == 2, "select two distinct physical CPU IDs");
    let mut mask = CpuSet::new();
    for cpu in &cpus {
        mask.set(*cpu)?;
    }
    sched_setaffinity(Pid::from_raw(0), &mask)?;
    let actual = sched_getaffinity(Pid::from_raw(0))?;
    let mut allowed = BTreeSet::new();
    for cpu in 0..CpuSet::count() {
        if actual.is_set(cpu)? {
            allowed.insert(cpu);
        }
    }
    ensure!(
        allowed == cpus,
        "CPU affinity differs from the requested pair"
    );
    Ok(allowed.into_iter().collect())
}

#[cfg(not(target_os = "linux"))]
pub fn affinity(_cpus: &str) -> Result<Vec<usize>> {
    anyhow::bail!("benchmark-stitch-case requires Linux CPU affinity")
}

pub fn cpu_seconds(pid: u32) -> Result<f64> {
    let fields = fs::read_to_string(format!("/proc/{pid}/stat"))?;
    let fields: Vec<_> = fields
        .rsplit_once(')')
        .context("invalid proc stat")?
        .1
        .split_whitespace()
        .collect();
    let user: u64 = fields.get(11).context("user CPU ticks")?.parse()?;
    let system: u64 = fields.get(12).context("system CPU ticks")?.parse()?;
    let ticks = nix::unistd::sysconf(nix::unistd::SysconfVar::CLK_TCK)?.context("clock ticks")?;
    ensure!(ticks > 0, "invalid clock tick size");
    Ok((user + system) as f64 / ticks as f64)
}

pub fn rss(pid: u32) -> Result<Value> {
    let text = fs::read_to_string(format!("/proc/{pid}/status"))?;
    let mut result = json!({});
    for key in ["VmRSS", "VmHWM"] {
        let value = text
            .lines()
            .find_map(|line| {
                line.split_once(':')
                    .filter(|(name, _)| *name == key)
                    .map(|(_, v)| v)
            })
            .context("missing process RSS")?;
        let size: u64 = value
            .split_whitespace()
            .next()
            .context("RSS size")?
            .parse()?;
        result[key] = json!(size);
    }
    Ok(result)
}

pub fn loadavg() -> Result<Vec<f64>> {
    let text = fs::read_to_string("/proc/loadavg")?;
    let numbers = text
        .split_whitespace()
        .take(3)
        .map(str::parse)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    ensure!(numbers.len() == 3, "invalid load average");
    Ok(numbers)
}

pub fn created_utc() -> Result<String> {
    crate::measure::command_output(
        Command::new("date").args(["-u", "+%Y-%m-%dT%H:%M:%S.%6N+00:00"]),
    )
}
