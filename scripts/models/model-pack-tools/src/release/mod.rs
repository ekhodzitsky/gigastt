//! Combined FP32 release verification and draft-only publication transaction.

mod application;
mod github;
mod manifest;
mod operations;
mod pins;
mod process;
mod strict_json;

pub use application::{
    CHECKED_CLOSURE, Closures, Credentials, ProductionChecks, ReleaseChecks, SigningTask,
    application_asset_names, local_application_assets,
};
pub use github::{
    AssetObject, Draft, DraftApi, DraftGuard, GithubDraft, check_draft, gh_repository,
};
pub use manifest::{
    Bundle, Manifest, RNNT, ReleaseSource, RnntBundle, SUPPLEMENTAL, SupplementalBundle,
    validate_manifest,
};
pub use operations::{PublishRequest, ReleaseRequest, publish_stage, verify_stage};
pub use pins::{AssetIdentity, AssetPin, Identities, Pins, file_pin};
pub use strict_json::strict_json;

pub const MODEL_CATALOGUE_ASSET: &str = "V4-MODEL-CATALOGUE.json";
pub const BENCHMARK_ASSET: &str = "V4-BENCHMARK-RECEIPT.json";
pub const MODEL_SUMS: &str = "V4-MODEL-SHA256SUMS.txt";
pub const MAX_ASSET_BYTES: u64 = 2 * 1024 * 1024 * 1024;
pub const MAX_METADATA_BYTES: usize = 1024 * 1024;
