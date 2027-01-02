//! Native Core ML models on macOS. All Objective-C calls stay inside this module.
#[cfg(all(feature = "ane", target_os = "macos"))]
pub mod encoder_session;
#[cfg(all(feature = "ane", target_os = "macos"))]
pub mod factory;
#[cfg(all(feature = "ane", target_os = "macos"))]
pub mod runtime;

#[cfg(target_os = "macos")]
pub mod bridge;
#[cfg(speaker_coreml)]
pub(super) mod speaker;
