//! Compile the bridge with the exact qualified compiler flags and bounded child lifetime.
use super::profile::Profile;
use anyhow::{Result, ensure};
use std::{
    ffi::OsString,
    path::Path,
    process::Command,
    thread,
    time::{Duration, Instant},
};

const DEADLINE: Duration = Duration::from_secs(120);

fn arguments(source: &Path, directory: &Path, profile: &Profile) -> Vec<OsString> {
    let mut args: Vec<OsString> = [
        "-std=c11", "-O2", "-fPIC", "-shared", "-fvisibility=hidden",
        "-Wall", "-Wextra", "-Werror",
        "-Wl,-z,defs,-z,now,--no-as-needed,--disable-new-dtags,--build-id=none,-soname,libgigastt_v4_mkl.so",
        "-Wl,-rpath,$ORIGIN",
    ].into_iter().map(OsString::from).collect();
    let mut search = OsString::from("-L");
    search.push(directory);
    args.push(search);
    args.push(source.join("mkl_bridge.c").into_os_string());
    for pin in &profile.libraries {
        args.push(format!("-l:{}", pin.file).into());
    }
    args.extend(
        ["-lm", "-ldl", "-pthread", "-o"]
            .into_iter()
            .map(OsString::from),
    );
    args.push(directory.join(&profile.shim.file).into_os_string());
    args
}

pub fn compile(cc: &Path, source: &Path, directory: &Path, profile: &Profile) -> Result<()> {
    let mut child = Command::new(cc)
        .args(arguments(source, directory, profile))
        .spawn()?;
    let deadline = Instant::now() + DEADLINE;
    loop {
        if let Some(status) = child.try_wait()? {
            ensure!(status.success(), "Qualified C compiler failed: {status}");
            return Ok(());
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            anyhow::bail!("Qualified C compiler deadline exceeded");
        }
        thread::sleep(Duration::from_millis(100));
    }
}

#[cfg(test)]
mod tests;
