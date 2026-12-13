//! First-profile artifact catalogue and path constraints.
use anyhow::{Result, ensure};
use serde::Deserialize;
use std::{collections::BTreeSet, fs::File, io::Read, path::Path};

const PROFILE_LIMIT: u64 = 64 * 1024;
const WHEEL: &str = "mkl-2024.2.0-py2.py3-none-manylinux1_x86_64.whl";
pub const DATA_PREFIX: &str = "mkl-2024.2.0.data/data/";
pub const METADATA: &str = "mkl-2024.2.0.dist-info/";
pub const LICENSE_PREFIX: &str = "mkl-2024.2.0.data/data/share/doc/mkl/licensing/";

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pin {
    pub file: String,
    pub bytes: u64,
    pub sha256: String,
}

impl Pin {
    pub fn valid(&self) -> bool {
        self.bytes > 0
            && self.sha256.len() == 64
            && self
                .sha256
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    schema_version: u32,
    pub wheel: Pin,
    version: String,
    shim_abi: u32,
    pub libraries: Vec<Pin>,
    pub shim: Pin,
    pub message_catalog: Pin,
}

fn basename(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.'))
        && name.as_bytes()[0].is_ascii_alphanumeric()
}

pub fn safe_relative(name: &str) -> bool {
    !name.is_empty()
        && !name.contains(['\\', '\0'])
        && name
            .split('/')
            .all(|part| !part.is_empty() && !matches!(part, "." | ".."))
}

impl Profile {
    pub fn load(source: &Path) -> Result<Self> {
        let mut bytes = Vec::new();
        File::open(source.join("mkl-profile.json"))?
            .take(PROFILE_LIMIT + 1)
            .read_to_end(&mut bytes)?;
        ensure!(
            bytes.len() <= PROFILE_LIMIT as usize,
            "Invalid MKL profile size"
        );
        let profile: Self = serde_json::from_slice(&bytes)?;
        profile.validate()?;
        Ok(profile)
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            self.schema_version == 1 && self.shim_abi == 1 && !self.version.is_empty(),
            "Unsupported MKL profile"
        );
        ensure!(
            self.wheel.file == WHEEL && self.wheel.valid() && self.wheel.bytes <= 256 * 1024 * 1024,
            "Invalid wheel pin"
        );
        ensure!(
            self.shim.file == "libgigastt_v4_mkl.so"
                && self.shim.valid()
                && self.shim.bytes <= 1024 * 1024,
            "Invalid bridge pin"
        );
        ensure!(
            self.message_catalog.file == "locale/en_US/mkl_msg.cat"
                && self.message_catalog.valid()
                && self.message_catalog.bytes <= 1024 * 1024,
            "Invalid catalog pin"
        );
        let mut names = BTreeSet::new();
        ensure!(self.libraries.len() == 12, "Invalid library set");
        for pin in &self.libraries {
            ensure!(
                pin.valid()
                    && basename(&pin.file)
                    && pin.file.starts_with("libmkl_")
                    && pin.file.ends_with(".so.2")
                    && pin.bytes <= 128 * 1024 * 1024
                    && names.insert(&pin.file),
                "Invalid or duplicate library pin"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
