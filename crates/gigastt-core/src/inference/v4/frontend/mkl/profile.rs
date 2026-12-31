//! Verify the pinned oneMKL group before opening its isolated namespace.
use crate::sha256::{Sha256, hex_lower};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{
    collections::BTreeSet,
    ffi::OsStr,
    io::Read,
    path::{Path, PathBuf},
};

pub(super) const PROFILE: &str = include_str!("../mkl-profile.json");
const SYSTEM_NAMES: &[&str] = &[
    "libc.so.6",
    "libm.so.6",
    "libdl.so.2",
    "libpthread.so.0",
    "ld-linux-x86-64.so.2",
];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Pin {
    pub(super) file: String,
    pub(super) bytes: u64,
    pub(super) sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Profile {
    schema_version: u32,
    #[serde(rename = "wheel")]
    _wheel: Pin,
    pub(super) version: String,
    pub(super) shim_abi: u32,
    libraries: Vec<Pin>,
    pub(super) shim: Pin,
    message_catalog: Pin,
}

pub(in crate::inference::v4::frontend) struct VerifiedRuntime {
    pub(super) dir: PathBuf,
    pub(super) profile: Profile,
    pub(super) expected_mapped: BTreeSet<PathBuf>,
}

impl Profile {
    fn artifacts(&self) -> impl Iterator<Item = &Pin> {
        self.libraries.iter().chain(std::iter::once(&self.shim))
    }
}

fn check_entries(dir: &Path, profile: &Profile) -> Result<()> {
    let allowed: BTreeSet<_> = profile
        .artifacts()
        .map(|p| OsStr::new(&p.file))
        .chain([OsStr::new("locale"), OsStr::new("license")])
        .collect();
    // $ORIGIN search includes glibc-hwcaps overlays. Reject unexpected root
    // entries before loading any code, not merely after a constructor runs.
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        ensure!(
            allowed.contains(entry.file_name().as_os_str()),
            "unexpected MKL runtime directory entry"
        );
        let ty = entry.file_type()?;
        ensure!(
            !ty.is_symlink(),
            "symlinks are not supported in MKL runtime directory"
        );
        if entry.file_name() == "locale" || entry.file_name() == "license" {
            ensure!(ty.is_dir(), "invalid runtime directory entry type");
        } else {
            ensure!(ty.is_file(), "invalid runtime artifact type");
        }
    }
    Ok(())
}

fn regular_dir(path: &Path) -> Result<()> {
    ensure!(
        std::fs::symlink_metadata(path)?.is_dir(),
        "runtime directory must not be a symlink"
    );
    Ok(())
}

pub(super) fn verify_file(dir: &Path, pin: &Pin) -> Result<()> {
    let path = dir.join(&pin.file);
    let meta = std::fs::symlink_metadata(&path)
        .with_context(|| format!("missing MKL artifact {}", pin.file))?;
    ensure!(
        meta.is_file() && meta.len() == pin.bytes,
        "invalid MKL artifact size or type: {}",
        pin.file
    );
    let file = std::fs::File::open(&path)?;
    let meta = file.metadata()?;
    ensure!(
        meta.is_file() && meta.len() == pin.bytes,
        "MKL artifact changed before reading: {}",
        pin.file
    );
    let limit = pin
        .bytes
        .checked_add(1)
        .context("MKL artifact size overflow")?;
    let mut reader = file.take(limit);
    let mut hash = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut count = 0u64;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        count += n as u64;
        hash.update(&buf[..n]);
    }
    ensure!(
        count == pin.bytes && hex_lower(&hash.finalize()) == pin.sha256,
        "MKL artifact SHA-256 mismatch: {}",
        pin.file
    );
    Ok(())
}

pub(in crate::inference::v4::frontend) fn validate_runtime_dir(
    dir: &Path,
) -> Result<VerifiedRuntime> {
    regular_dir(dir).context("invalid MKL runtime directory")?;
    let dir = dir.canonicalize()?;
    let profile: Profile = serde_json::from_str(PROFILE).context("invalid built-in MKL profile")?;
    ensure!(
        profile.schema_version == 1 && profile.libraries.len() == 12 && profile.shim_abi == 1,
        "invalid built-in MKL profile"
    );
    check_entries(&dir, &profile)?;
    regular_dir(&dir.join("locale"))?;
    regular_dir(&dir.join("locale/en_US"))?;
    let mut expected_mapped = BTreeSet::new();
    for pin in profile.artifacts() {
        verify_file(&dir, pin)?;
        expected_mapped.insert(dir.join(&pin.file));
    }
    verify_file(&dir, &profile.message_catalog)?;
    Ok(VerifiedRuntime {
        dir,
        profile,
        expected_mapped,
    })
}

pub(super) fn reject_arithmetic_overrides() -> Result<()> {
    // These oneMKL knobs can change dispatch, numerical reproducibility or
    // threading. The first profile was qualified without them. Do not mutate
    // the caller's process environment or silently ignore an explicit override.
    for name in [
        "MKL_CBWR",
        "MKL_ENABLE_INSTRUCTIONS",
        "MKL_DEBUG_CPU_TYPE",
        "MKL_THREADING_LAYER",
        "MKL_INTERFACE_LAYER",
        "MKL_DYNAMIC",
        "MKL_NUM_THREADS",
        "MKL_DOMAIN_NUM_THREADS",
        "MKL_NUM_STRIPES",
        "MKL_ENABLE_AVX512",
    ] {
        ensure!(
            std::env::var_os(name).is_none(),
            "unsupported MKL override for qualified v4 frontend: {name}"
        );
    }
    Ok(())
}

pub(super) fn verify_namespace_paths(
    paths: &[PathBuf],
    expected: &BTreeSet<PathBuf>,
) -> Result<()> {
    let mut actual = BTreeSet::new();
    for path in paths {
        ensure!(
            path.is_absolute(),
            "unexpected non-absolute MKL namespace path"
        );
        let canonical = path.canonicalize()?;
        if expected.contains(&canonical) {
            ensure!(
                actual.insert(canonical),
                "duplicate MKL artifact in namespace"
            );
        } else {
            let name = path
                .file_name()
                .and_then(OsStr::to_str)
                .context("invalid system library name")?;
            ensure!(
                SYSTEM_NAMES.contains(&name)
                    && (canonical.starts_with("/usr/lib") || canonical.starts_with("/lib")),
                "unexpected library in isolated MKL namespace"
            );
        }
    }
    ensure!(
        &actual == expected,
        "isolated MKL namespace does not contain exact verified closure"
    );
    Ok(())
}

pub(super) fn check_abi(actual: u32, expected: u32) -> Result<()> {
    ensure!(actual == expected, "unsupported MKL bridge ABI");
    Ok(())
}
pub(super) fn check_version(actual: &str, expected: &str) -> Result<()> {
    ensure!(actual == expected, "unqualified MKL version");
    Ok(())
}
