#![forbid(unsafe_code)]

pub use gigastt_batch::batch;
pub use gigastt_core::*;
pub mod boot;
pub mod server;
#[cfg(v4_inference)]
mod v4_file;

#[cfg(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu"))]
pub mod model_pack;
