//! Parse native Cargo Hack commands and verify observed progress rows.

use super::receipt::{Command, Identity, Plan, Row, command_identity};
use crate::proof::{Manifests, ORIGINAL, REDUCED};
use anyhow::{Context, Result, ensure};
use regex::Regex;
use std::{
    collections::BTreeSet,
    env,
    io::{self, BufRead, BufReader, Write},
    path::Path,
    process::Command as Process,
};

const ANSI: &str = r"\x1b\[[0-?]*[ -/]*[@-~]";
const PROGRESS: &str =
    r"(?:info: |::group::|##\[group\])running `([^`]+)` on ([\w-]+) \((\d+)/(\d+)\)";

/// Select native matrix command and raw inventory. Fallback only handles proof errors.
pub fn select_inventory() -> Result<(super::Mode, &'static [&'static str], Vec<String>)> {
    select_with(crate::proof::prove(), crate::proof::native_inventory)
}

/// Testable fallback seam: a compile failure is never a proof failure.
pub fn select_with(
    result: Result<(Vec<String>, Vec<String>)>,
    native: impl FnOnce(&[&str]) -> Result<Vec<String>>,
) -> Result<(super::Mode, &'static [&'static str], Vec<String>)> {
    match result {
        Ok((_, reduced)) => Ok((super::Mode::Reduced, REDUCED, reduced)),
        Err(error) => {
            println!("Alias proof unavailable ({error:#}); partitioning complete native matrix");
            io::stdout().flush()?;
            Ok((super::Mode::Original, ORIGINAL, native(ORIGINAL)?))
        }
    }
}

/// Normalize native manifest paths without changing the command arguments or order.
pub fn parse_inventory(raw: &[String], manifests: &Manifests) -> Result<Plan> {
    let root = env::current_dir()?;
    let mut plan = Vec::new();
    let mut seen = BTreeSet::new();
    for line in raw {
        let mut command = crate::split_command(line)?;
        ensure!(
            command.len() >= 4
                && command[..3] == ["cargo", "check", "--locked"]
                && command
                    .iter()
                    .filter(|arg| *arg == "--manifest-path")
                    .count()
                    == 1,
            "unreviewed native command: {line}"
        );
        let index = manifest_index(&command)? + 1;
        let value = command.get(index).context("missing native manifest path")?;
        let path = Path::new(value);
        let relative = if path.is_absolute() {
            path.strip_prefix(&root)?
        } else {
            path
        };
        command[index] = relative
            .to_str()
            .context("invalid manifest path")?
            .to_owned();
        let name = manifests
            .get(&command[index])
            .with_context(|| format!("unknown workspace manifest: {}", command[index]))?;
        ensure!(
            seen.insert(command.clone()),
            "empty or duplicate native inventory"
        );
        plan.push((command, name.clone()));
    }
    ensure!(!plan.is_empty(), "empty or duplicate native inventory");
    Ok(plan)
}

fn manifest_index(command: &[String]) -> Result<usize> {
    command
        .iter()
        .position(|arg| arg == "--manifest-path")
        .context("missing native manifest path")
}

/// Identity of the whole normalized native inventory (not just this shard).
pub fn inventory_identity(plan: &Plan) -> Result<Identity> {
    command_identity(
        &plan
            .iter()
            .map(|(command, _)| command.clone())
            .collect::<Vec<_>>(),
    )
}

struct ProgressPatterns {
    ansi: Regex,
    progress: Regex,
}

impl ProgressPatterns {
    fn new() -> Result<Self> {
        Ok(Self {
            ansi: Regex::new(ANSI)?,
            progress: Regex::new(&format!("^{PROGRESS}$"))?,
        })
    }
    fn clean<'a>(&self, line: &'a str) -> std::borrow::Cow<'a, str> {
        self.ansi.replace_all(line, "")
    }
    fn is_progress(&self, line: &str) -> bool {
        self.progress.is_match(self.clean(line).trim())
    }
}

fn progress_row(
    line: &str,
    plan: &Plan,
    last: usize,
    patterns: &ProgressPatterns,
) -> Result<Option<Row>> {
    let clean = patterns.clean(line);
    let Some(matched) = patterns.progress.captures(clean.trim()) else {
        return Ok(None);
    };
    let index: usize = matched[3].parse()?;
    let total: usize = matched[4].parse()?;
    ensure!(
        total == plan.len() && index >= 1 && index <= total && last < index,
        "invalid native progress order or count"
    );
    let (command, package) = &plan[index - 1];
    let mut expected: Command = command.clone();
    let manifest = manifest_index(command)?;
    expected.drain(manifest..manifest + 2);
    ensure!(
        &matched[2] == package && crate::split_command(&matched[1])? == expected,
        "native command differs at index {index}"
    );
    Ok(Some((index, command.clone())))
}

/// Preserve only actual physical commands from strict native progress lines.
pub fn progress_rows(lines: &[String], plan: &Plan) -> Result<Vec<Row>> {
    let patterns = ProgressPatterns::new()?;
    let mut rows = Vec::new();
    let mut last = 0;
    for line in lines {
        if let Some(row) = progress_row(line, plan, last, &patterns)? {
            last = row.0;
            rows.push(row);
        }
    }
    ensure!(!rows.is_empty(), "no physical native checks observed");
    Ok(rows)
}

fn read_progress(reader: impl BufRead, plan: &Plan) -> Result<Vec<String>> {
    let patterns = ProgressPatterns::new()?;
    let mut progress = Vec::new();
    let mut reader = reader;
    let mut line = Vec::new();
    let mut overflow = false;
    while reader.read_until(b'\n', &mut line)? > 0 {
        let text = String::from_utf8_lossy(&line);
        print!("{text}");
        io::stdout().flush()?;
        if patterns.is_progress(&text) {
            if progress.len() < plan.len() {
                progress.push(text.into_owned());
            } else {
                overflow = true;
            }
        }
        line.clear();
    }
    ensure!(!overflow, "unexpected extra native progress");
    Ok(progress)
}

/// Execute exactly one Cargo Hack partition, retaining merged compiler logs.
pub fn run_partition(command: &[&str], partition: u32, plan: &Plan) -> Result<Vec<Row>> {
    let divisor = super::PARTITIONS.len();
    let (reader, writer) = io::pipe()?;
    let mut child = Process::new(command.first().context("empty native command")?)
        .args(&command[1..])
        .args(["--partition", &format!("{partition}/{divisor}")])
        .stdout(writer.try_clone()?)
        .stderr(writer)
        .spawn()?;
    let progress = read_progress(BufReader::new(reader), plan);
    let status = child.wait()?;
    ensure!(status.success(), "native compiler failed: {status}");
    progress_rows(&progress?, plan)
}
