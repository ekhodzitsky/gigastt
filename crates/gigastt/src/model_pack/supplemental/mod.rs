//! Bounded, deterministic supplemental model-pack volume distribution.

mod bundle;
mod catalogue;
mod index;
mod plan;

pub use bundle::{
    build_bundle, download_bundle, install_bundle, reproduce_bundle, verify_installed,
};
pub use catalogue::catalogue_plan;
pub use index::{Index, VolumeRow, encode_index, read_index};
pub use plan::{Plan, PlanMetadata, Volume, make_plan, source_paths};
