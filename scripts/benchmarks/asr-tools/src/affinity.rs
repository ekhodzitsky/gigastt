//! Apply one bounded CPU affinity to both binaries and restore it after any failure.

use anyhow::{Result, ensure};
use serde_json::Value;

/// Linux affinity labels used by the dedicated probe.
pub fn affinity_label(cpus: &[u64]) -> Result<String> {
    ensure!(matches!(cpus.len(), 1 | 2), "invalid CPU affinity");
    ensure!(
        cpus.windows(2).all(|pair| pair[0] < pair[1]),
        "invalid CPU affinity order/duplicates"
    );
    if cpus.len() == 2 && cpus[0].checked_add(1) == Some(cpus[1]) {
        Ok(format!("{}-{}", cpus[0], cpus[1]))
    } else {
        Ok(cpus
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(","))
    }
}

pub fn report_cpus(value: &Value) -> Result<Vec<u64>> {
    let cpus = value
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("invalid CPU affinity"))?;
    cpus.iter()
        .map(|cpu| {
            cpu.as_u64()
                .ok_or_else(|| anyhow::anyhow!("invalid CPU affinity"))
        })
        .collect()
}

/// Restore the original affinity even if the setter or measurement fails.
pub fn pin_with<T>(
    original: &[u64],
    mut set: impl FnMut(&[u64]) -> Result<()>,
    job: impl FnOnce(&[u64]) -> Result<T>,
) -> Result<T> {
    let mut sorted = original.to_vec();
    sorted.sort_unstable();
    sorted.truncate(2);
    affinity_label(&sorted)?;
    let result = set(&sorted).and_then(|_| job(&sorted));
    set(original)?;
    result
}

#[cfg(target_os = "linux")]
fn current_cpus() -> Result<Vec<u64>> {
    use nix::{
        sched::{CpuSet, sched_getaffinity},
        unistd::Pid,
    };
    let set = sched_getaffinity(Pid::from_raw(0))?;
    let mut cpus = Vec::new();
    for cpu in 0..CpuSet::count() {
        if set.is_set(cpu)? {
            cpus.push(cpu as u64);
        }
    }
    Ok(cpus)
}

#[cfg(target_os = "linux")]
fn set_cpus(cpus: &[u64]) -> Result<()> {
    use nix::{
        sched::{CpuSet, sched_setaffinity},
        unistd::Pid,
    };
    let mut set = CpuSet::new();
    for cpu in cpus {
        set.set(usize::try_from(*cpu)?)?;
    }
    sched_setaffinity(Pid::from_raw(0), &set)?;
    Ok(())
}

pub fn pinned_cpus<T>(job: impl FnOnce(&[u64]) -> Result<T>) -> Result<T> {
    #[cfg(target_os = "linux")]
    {
        pin_with(&current_cpus()?, set_cpus, job)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = job;
        anyhow::bail!("RSS protocol requires Linux")
    }
}
