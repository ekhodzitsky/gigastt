//! Long-form acceptance: per-case deletion runs, bounded resource ratios, aggregate WER.
mod compare;
mod measurement;
pub use compare::compare;
pub use measurement::{Options, run};
