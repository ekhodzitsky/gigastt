//! Read the index, committed trees and blobs directly from Git.

use crate::{Failure, Result, Scanner};
use std::{
    io::{BufRead, BufReader, Read, Write},
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
};

pub fn output(args: &[&str]) -> Result<Vec<u8>> {
    let result = Command::new("git").args(args).output()?;
    if !result.status.success() {
        return Err(Failure::Git);
    }
    Ok(result.stdout)
}

pub fn text(args: &[&str]) -> Result<String> {
    Ok(String::from_utf8(output(args)?)?)
}

struct Entry {
    path: String,
    oid: String,
}

fn records(raw: &[u8]) -> impl Iterator<Item = &[u8]> {
    raw.split(|byte| *byte == 0).filter(|item| !item.is_empty())
}

fn parse_record(raw: &[u8]) -> Result<(&str, &str)> {
    std::str::from_utf8(raw)?
        .split_once('\t')
        .ok_or(Failure::Invalid)
}

fn three_fields(text: &str) -> Result<[&str; 3]> {
    let values: Vec<_> = text.split_whitespace().collect();
    values.try_into().map_err(|_| Failure::Invalid)
}

pub fn check_index(scanner: &Scanner) -> Result<Vec<String>> {
    let mut entries = Vec::new();
    let mut errors = Vec::new();
    for record in records(&output(&["ls-files", "--stage", "-z"])?) {
        let (metadata, path) = parse_record(record)?;
        let [mode, oid, stage] = three_fields(metadata)?;
        if stage != "0" {
            return Err(Failure::Invalid);
        }
        if mode == "160000" {
            errors.extend(scanner.check_path(path)?);
        } else {
            entries.push(Entry {
                path: path.into(),
                oid: oid.into(),
            });
        }
    }
    errors.extend(check_blobs(scanner, entries)?);
    Ok(errors)
}

pub fn check_tree(scanner: &Scanner, revision: &str) -> Result<Vec<String>> {
    let mut entries = Vec::new();
    let mut errors = Vec::new();
    for record in records(&output(&["ls-tree", "-r", "-z", revision])?) {
        let (metadata, path) = parse_record(record)?;
        let [_, kind, oid] = three_fields(metadata)?;
        if kind == "blob" {
            entries.push(Entry {
                path: path.into(),
                oid: oid.into(),
            });
        } else {
            errors.extend(scanner.check_path(path)?);
        }
    }
    errors.extend(check_blobs(scanner, entries)?);
    Ok(errors)
}

fn check_blobs(scanner: &Scanner, entries: Vec<Entry>) -> Result<Vec<String>> {
    let mut batch = Batch::start()?;
    let mut errors = Vec::new();
    for entry in entries {
        errors.extend(scanner.check_file(&entry.path, &batch.read_blob(&entry.oid)?)?);
    }
    batch.finish()?;
    Ok(errors)
}

/// A sequential batch session avoids buffering every blob at once or
/// deadlocking on Git's pipe when inspecting large repositories.
struct Batch {
    child: Child,
    writer: Option<ChildStdin>,
    reader: BufReader<ChildStdout>,
}

impl Batch {
    fn start() -> Result<Self> {
        let mut child = Command::new("git")
            .args(["cat-file", "--batch"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;
        let writer = child.stdin.take().ok_or(Failure::Io)?;
        let reader = BufReader::new(child.stdout.take().ok_or(Failure::Io)?);
        Ok(Self {
            child,
            writer: Some(writer),
            reader,
        })
    }

    fn read_blob(&mut self, oid: &str) -> Result<Vec<u8>> {
        let writer = self.writer.as_mut().ok_or(Failure::Io)?;
        writeln!(writer, "{oid}")?;
        writer.flush()?;
        let mut line = String::new();
        self.reader.read_line(&mut line)?;
        let [actual_oid, kind, size] = three_fields(&line)?;
        if actual_oid != oid || kind != "blob" {
            return Err(Failure::Invalid);
        }
        let count: usize = size.parse().map_err(|_| Failure::Invalid)?;
        let mut data = Vec::new();
        data.try_reserve_exact(count)
            .map_err(|_| Failure::Invalid)?;
        self.reader
            .by_ref()
            .take(count as u64)
            .read_to_end(&mut data)?;
        if data.len() != count {
            return Err(Failure::Invalid);
        }
        let mut ending = [0];
        self.reader.read_exact(&mut ending)?;
        if ending != *b"\n" {
            return Err(Failure::Invalid);
        }
        Ok(data)
    }

    fn finish(mut self) -> Result<()> {
        self.writer.take();
        if !self.child.wait()?.success() {
            return Err(Failure::Git);
        }
        Ok(())
    }
}

impl Drop for Batch {
    fn drop(&mut self) {
        // On error, discard a potentially blocked batch child.
        self.writer.take();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
