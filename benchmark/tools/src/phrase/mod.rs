//! Local CPU phrase-loss diagnostic. Outputs must remain private unless reviewed.
pub mod alignment;
pub mod extract;
mod process;
mod runner;

pub use runner::{Args, run};
