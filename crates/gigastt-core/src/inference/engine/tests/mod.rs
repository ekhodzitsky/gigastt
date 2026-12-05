//! Engine unit tests, split by concern.

pub(super) use super::*;
use crate::inference::WordInfo;

pub(super) fn word(text: &str, start: f64, end: f64) -> WordInfo {
    WordInfo::new(text, start, end, 1.0, None)
}

#[cfg(feature = "file-decode")]
mod author_oracle;
mod backends;
mod cancellation;
mod commit_policy;
mod finalization;
mod load;
mod mock;
mod paths;
#[cfg(feature = "file-decode")]
mod predictor_probe;
mod stream;
mod transcribe;

#[cfg(feature = "file-decode")]
mod runtime_workspace;

mod ctc_outputs;
mod ctc_prefix;

mod speech_admission;
