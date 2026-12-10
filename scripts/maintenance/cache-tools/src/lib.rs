//! Read-only cache inventory: explicit manifest, bounded observations, no cleanup.
mod activity;
mod filesystem;
mod git;
mod inventory;
mod manifest;

pub use git::{Worktrees, read_worktrees};
pub use inventory::{InventoryOptions, Limits, inventory};
pub use manifest::{Manifest, read_manifest};
