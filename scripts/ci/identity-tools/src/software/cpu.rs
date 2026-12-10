//! Attest the visible cgroup v2 quota lineage and CPU topology.

use crate::{
    ProofError, Result,
    commands::{digest, python_json},
    require,
};
use regex::Regex;
use serde_json::json;
use std::{
    collections::BTreeSet,
    fs,
    io::ErrorKind,
    path::{Component, Path, PathBuf},
};

fn valid_quota(quota: &str) -> bool {
    let Some((value, period)) = quota.split_once(' ') else {
        return false;
    };
    positive(period) && (value == "max" || positive(value))
}

fn positive(value: &str) -> bool {
    !value.is_empty() && !value.starts_with('0') && value.bytes().all(|byte| byte.is_ascii_digit())
}

/// Require every non-root cpu.max and a canonical lineage wholly below the verified root.
pub fn cgroup_quota_chain(lineage: &Path, root: &Path) -> Result<Vec<String>> {
    require(
        lineage.starts_with(root)
            && !lineage
                .components()
                .any(|part| part == Component::ParentDir)
            && lineage.is_dir()
            && lineage.canonicalize()? == lineage,
        "unreviewed CPU control path",
    )?;
    let mut quotas = Vec::new();
    for path in lineage
        .ancestors()
        .take_while(|path| path.starts_with(root))
    {
        match fs::read_to_string(path.join("cpu.max")) {
            Ok(value) => {
                let quota = value.trim();
                require(valid_quota(quota), "unreviewed CPU quota format")?;
                quotas.push(quota.to_owned());
            }
            Err(error) if error.kind() == ErrorKind::NotFound => {
                require(path == root, "non-root CPU quota unavailable")?;
                quotas.push("root-unlimited".to_owned());
            }
            Err(error) => return Err(error.into()),
        }
    }
    Ok(quotas)
}

/// Validate the mount description before returning the candidate cgroup path.
pub fn cgroup_lineage(mountinfo: &str, cgroup: &str, root: &Path) -> Result<PathBuf> {
    let root_text = root.to_str().ok_or(ProofError::Unavailable("ValueError"))?;
    let mut mounts = Vec::new();
    for line in mountinfo.lines() {
        let Some((left, right)) = line.split_once(" - ") else {
            continue;
        };
        let fields: Vec<_> = left.split_whitespace().collect();
        if fields.len() < 5 {
            continue;
        }
        require(
            !fields[4].starts_with(&format!("{root_text}/")),
            "nested CPU control mount",
        )?;
        if fields[4] == root_text {
            let kind = right.split_whitespace().next().ok_or_else(crate::missing)?;
            mounts.push((fields[3], kind));
        }
    }
    require(mounts == [("/", "cgroup2")], "unreviewed CPU control mount")?;
    let pattern =
        Regex::new(r"\A0::(/[^\n]*)\n?\z").map_err(|_| ProofError::Unavailable("ValueError"))?;
    let captures = pattern.captures(cgroup);
    require(captures.is_some(), "unreviewed CPU control hierarchy")?;
    let path = captures.ok_or_else(crate::missing)?[1]
        .trim_start_matches('/')
        .to_owned();
    Ok(root.join(path))
}

fn visible_cpu_quota() -> Result<Vec<String>> {
    let root = Path::new("/sys/fs/cgroup");
    let mountinfo = fs::read_to_string("/proc/self/mountinfo")?;
    let cgroup = fs::read_to_string("/proc/self/cgroup")?;
    let lineage = cgroup_lineage(&mountinfo, &cgroup, root)?;
    cgroup_quota_chain(&lineage, root)
}

pub(super) fn cpu_identity() -> Result<(String, Vec<String>)> {
    let cpu = fs::read_to_string("/proc/cpuinfo")?;
    let mut values = BTreeSet::new();
    for row in cpu
        .lines()
        .filter(|row| row.starts_with("model name") || row.starts_with("flags"))
    {
        values.insert(row.split_once(':').ok_or_else(crate::missing)?.1.trim());
    }
    require(!values.is_empty(), "missing CPU information")?;
    let identity = digest(python_json(&json!(values), false)?.as_bytes());
    Ok((identity, visible_cpu_quota()?))
}

pub(super) fn affinity() -> Result<usize> {
    #[cfg(target_os = "linux")]
    {
        let cpus = nix::sched::sched_getaffinity(nix::unistd::Pid::from_raw(0))
            .map_err(|_| ProofError::Unavailable("OSError"))?;
        let mut count = 0;
        for cpu in 0..nix::sched::CpuSet::count() {
            if cpus
                .is_set(cpu)
                .map_err(|_| ProofError::Unavailable("OSError"))?
            {
                count += 1;
            }
        }
        Ok(count)
    }
    #[cfg(not(target_os = "linux"))]
    Err(ProofError::Unavailable("OSError"))
}
