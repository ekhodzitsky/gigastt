//! Resolve the checked-out qualification inputs (override only for isolated tool tests).
use std::path::PathBuf;

pub fn root() -> PathBuf {
    std::env::var_os("GIGASTT_CONTAINER_TEST_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.."))
}
