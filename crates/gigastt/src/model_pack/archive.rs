//! Canonical USTAR archive format and streaming, bounded single-member gzip IO.

use crate::model_pack::digest::{CHUNK, HashReader, HashWriter, Payload, transfer};
use crate::model_pack::filesystem::{regular_reader, set_mode};
use anyhow::{Context, Result, ensure};
use flate2::{Compression, GzBuilder, bufread::GzDecoder};
use std::{
    collections::BTreeMap,
    fs::{self, OpenOptions},
    io::{BufRead, BufReader, Cursor, Read, Write},
    path::{Path, PathBuf},
};

pub const RAW_VOLUME_CAP: u64 = 1_700_000_000;
pub const METADATA_RESERVE: u64 = 1_048_576;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Member {
    pub destination: String,
    pub payload: Payload,
}

pub type Members = BTreeMap<String, Member>;
pub type Sources = BTreeMap<String, PathBuf>;

pub fn padding(size: u64) -> u64 {
    (512 - size % 512) % 512
}

pub fn end_padding(size: u64) -> u64 {
    let end = 1024;
    end + (10240 - (size + end) % 10240) % 10240
}

pub fn tar_cost(size: u64) -> u64 {
    512 + size + padding(size)
}

/// Exact regular-file USTAR header emitted by the legacy packager.
pub fn header(name: &str, size: u64) -> Result<[u8; 512]> {
    ensure!(
        safe_relative(name) && name.len() <= 100,
        "Invalid canonical member name"
    );
    ensure!(size <= RAW_VOLUME_CAP, "Invalid canonical member size");
    let mut header = [0; 512];
    header[..name.len()].copy_from_slice(name.as_bytes());
    header[100..108].copy_from_slice(b"0000644\0");
    header[108..116].copy_from_slice(b"0000000\0");
    header[116..124].copy_from_slice(b"0000000\0");
    header[124..135].copy_from_slice(format!("{size:011o}").as_bytes());
    header[136..148].copy_from_slice(b"00000000000\0");
    header[148..156].fill(b' ');
    header[156] = b'0';
    header[257..263].copy_from_slice(b"ustar\0");
    header[263..265].copy_from_slice(b"00");
    let checksum: u64 = header.iter().map(|byte| u64::from(*byte)).sum();
    header[148..156].copy_from_slice(format!("{checksum:06o}\0 ").as_bytes());
    Ok(header)
}

pub fn write_archive(
    output: impl Write,
    members: &Members,
    sources: &Sources,
) -> Result<(u64, String)> {
    let mut gzip = GzBuilder::new()
        .mtime(0)
        .operating_system(255)
        .write(HashWriter::new(output), Compression::fast());
    let mut total = 0;
    for (name, member) in members {
        gzip.write_all(&header(name, member.payload.size)?)?;
        write_member(&mut gzip, member, sources)?;
        gzip.write_all(&vec![0; padding(member.payload.size) as usize])?;
        total += tar_cost(member.payload.size);
    }
    gzip.write_all(&vec![0; end_padding(total) as usize])?;
    let mut sink = gzip.finish()?;
    sink.flush()?;
    Ok(sink.finish())
}

fn write_member(output: &mut impl Write, member: &Member, sources: &Sources) -> Result<()> {
    if let Some(bytes) = &member.payload.data {
        return transfer(
            &mut Cursor::new(bytes),
            output,
            &member.payload,
            &member.destination,
        );
    }
    let source = sources
        .get(&member.destination)
        .context("Missing exact runtime export")?;
    let mut source = regular_reader(source)?;
    ensure!(
        source.metadata()?.len() == member.payload.size,
        "Wrong size for pinned export: {}",
        member.destination
    );
    transfer(&mut source, output, &member.payload, &member.destination)?;
    ensure!(
        source.read(&mut [0])? == 0,
        "Unexpected extra export bytes: {}",
        member.destination
    );
    Ok(())
}

fn require_bytes(source: &mut impl Read, expected: &[u8], label: &str) -> Result<()> {
    let mut actual = vec![0; expected.len()];
    source
        .read_exact(&mut actual)
        .with_context(|| format!("Truncated archive {label}"))?;
    ensure!(actual == expected, "Unexpected archive {label}");
    Ok(())
}

/// Compare canonical headers before writing any member, and reject extra gzip
/// members and trailing compressed/decompressed bytes.
pub fn unpack_archive(source: impl Read, staging: &Path, members: &Members) -> Result<String> {
    let reader = BufReader::with_capacity(CHUNK, HashReader::new(source));
    let mut gzip = GzDecoder::new(reader);
    let mut total = 0;
    for (name, member) in members {
        require_bytes(
            &mut gzip,
            &header(name, member.payload.size)?,
            &format!("header for {name}"),
        )?;
        unpack_member(&mut gzip, staging, member)?;
        require_bytes(
            &mut gzip,
            &vec![0; padding(member.payload.size) as usize],
            "member padding",
        )?;
        total += tar_cost(member.payload.size);
    }
    require_bytes(
        &mut gzip,
        &vec![0; end_padding(total) as usize],
        "end padding",
    )?;
    ensure!(
        gzip.read(&mut [0])? == 0,
        "Unexpected trailing archive payload"
    );
    let mut reader = gzip.into_inner();
    ensure!(
        reader.fill_buf()?.is_empty(),
        "Unexpected trailing compressed bytes"
    );
    Ok(reader.into_inner().finish())
}

fn unpack_member(source: &mut impl Read, staging: &Path, member: &Member) -> Result<()> {
    ensure!(
        safe_relative(&member.destination),
        "Invalid destination path"
    );
    let destination = staging.join(&member.destination);
    fs::create_dir_all(destination.parent().context("Invalid destination parent")?)?;
    let mut out = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&destination)?;
    transfer(source, &mut out, &member.payload, &member.destination)?;
    out.sync_all()?;
    set_mode(&destination, 0o644)?;
    Ok(())
}

pub fn valid_basename(name: &str) -> bool {
    let bytes = name.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= 255
        && bytes[0].is_ascii_alphanumeric()
        && bytes
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

pub fn safe_relative(name: &str) -> bool {
    !name.is_empty() && name.split('/').all(valid_basename)
}
