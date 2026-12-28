//! Offline MKL runtime preparation and bounded loopback v4 consumer verification.
pub mod consumer;
pub mod mkl;

pub(crate) use gigastt_tool_support::{digest as sha256, hex};

#[cfg(test)]
mod test_support;
