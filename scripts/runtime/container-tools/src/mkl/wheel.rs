//! Extract only pinned regular members from the private wheel and verify its RECORD.
use super::{
    guard::transfer,
    profile::{DATA_PREFIX, LICENSE_PREFIX, METADATA, Pin, Profile, safe_relative},
};
use anyhow::{Context, Result, ensure};
use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::{Read, Seek},
    path::Path,
};
use zip::{ZipArchive, read::ZipFile};

const MAX_ENTRIES: usize = 4096;
const MAX_RECORD: u64 = 1024 * 1024;
const MAX_LICENSE: u64 = 16 * 1024 * 1024;
const MAX_LICENSE_TOTAL: u64 = 64 * 1024 * 1024;

struct Row {
    digest: String,
    size: String,
}
struct Record {
    rows: BTreeMap<String, Row>,
}

impl Record {
    fn parse(bytes: &[u8]) -> Result<Self> {
        let mut rows = BTreeMap::new();
        let mut reader = csv::ReaderBuilder::new()
            .has_headers(false)
            .from_reader(bytes);
        for row in reader.records() {
            let row = row?;
            ensure!(
                row.len() == 3 && rows.len() < MAX_ENTRIES,
                "Invalid wheel RECORD row"
            );
            let name = row[0].to_owned();
            ensure!(
                safe_relative(&name) && !rows.contains_key(&name),
                "Invalid or duplicate wheel RECORD path"
            );
            rows.insert(
                name,
                Row {
                    digest: row[1].to_owned(),
                    size: row[2].to_owned(),
                },
            );
        }
        Ok(Self { rows })
    }

    fn pin(&self, name: &str, limit: u64) -> Result<Pin> {
        let row = self.rows.get(name).context("Missing wheel RECORD member")?;
        let hash = row
            .digest
            .strip_prefix("sha256=")
            .context("Missing wheel RECORD digest")?;
        let hash = URL_SAFE_NO_PAD.decode(hash.trim_end_matches('='))?;
        let size = row.size.parse::<u64>()?;
        ensure!(
            hash.len() == 32 && size > 0 && size <= limit,
            "Invalid wheel RECORD digest or size"
        );
        Ok(Pin {
            file: name.to_owned(),
            bytes: size,
            sha256: crate::hex(&hash),
        })
    }

    fn licenses(&self) -> Vec<String> {
        let mut names = vec![format!("{METADATA}LICENSE.txt")];
        names.extend(
            self.rows
                .keys()
                .filter(|name| name.starts_with(LICENSE_PREFIX))
                .cloned(),
        );
        names
    }
}

fn regular(member: &ZipFile<'_, impl Read + Seek>) -> bool {
    member.is_file()
        && member
            .unix_mode()
            .is_none_or(|mode| matches!(mode & 0o170000, 0 | 0o100000))
}

fn read_record<R: Read + Seek>(archive: &mut ZipArchive<R>) -> Result<Record> {
    ensure!(
        !archive.has_duplicate_names() && archive.len() <= MAX_ENTRIES,
        "Unexpected wheel member inventory"
    );
    let mut file = archive.by_name(&format!("{METADATA}RECORD"))?;
    ensure!(
        regular(&file) && file.size() > 0 && file.size() <= MAX_RECORD,
        "Invalid wheel RECORD member"
    );
    let size = file.size();
    let mut bytes = Vec::new();
    file.by_ref().take(MAX_RECORD + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() as u64 == size, "Unexpected RECORD size");
    Record::parse(&bytes)
}

fn extract_member<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    member: &str,
    pin: &Pin,
    output: &Path,
) -> Result<()> {
    ensure!(safe_relative(member), "Invalid wheel member path");
    let mut source = archive.by_name(member)?;
    ensure!(
        regular(&source) && source.size() == pin.bytes,
        "Unqualified wheel member type or size: {member}"
    );
    fs::create_dir_all(output.parent().context("Invalid member destination")?)?;
    let mut file = File::create_new(output)?;
    transfer(&mut source, &mut file, pin)?;
    file.sync_all()?;
    Ok(())
}

fn extract_pinned<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    record: &Record,
    profile: &Profile,
    output: &Path,
) -> Result<()> {
    for pin in profile
        .libraries
        .iter()
        .chain(std::iter::once(&profile.message_catalog))
    {
        let name = format!("{DATA_PREFIX}lib/{}", pin.file);
        let declared = record.pin(&name, pin.bytes)?;
        ensure!(
            declared.bytes == pin.bytes && declared.sha256 == pin.sha256,
            "Wheel RECORD disagrees with pinned artifact: {}",
            pin.file
        );
        extract_member(archive, &name, pin, &output.join(&pin.file))?;
    }
    Ok(())
}

fn extract_licenses<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    record: &Record,
    output: &Path,
) -> Result<()> {
    let mut names = BTreeSet::new();
    let mut total = 0;
    for member in record.licenses() {
        let pin = record.pin(&member, MAX_LICENSE)?;
        let name = Path::new(&member)
            .file_name()
            .context("Invalid license basename")?;
        ensure!(names.insert(name.to_owned()), "Duplicate license basename");
        total += pin.bytes;
        ensure!(
            total <= MAX_LICENSE_TOTAL,
            "Wheel license size limit exceeded"
        );
        extract_member(archive, &member, &pin, &output.join("license").join(name))?;
    }
    Ok(())
}

pub fn extract(private_wheel: File, output: &Path, profile: &Profile) -> Result<()> {
    let mut archive = ZipArchive::new(private_wheel)?;
    let record = read_record(&mut archive)?;
    extract_pinned(&mut archive, &record, profile, output)?;
    extract_licenses(&mut archive, &record, output)
}

#[cfg(test)]
mod tests;
