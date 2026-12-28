//! Keep the CLI and server on the same supported v4 targets.
use std::env;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rustc-check-cfg=cfg(v4_inference)");
    let mkl = env::var_os("CARGO_FEATURE_V4_MKL").is_some()
        && env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux")
        && env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86_64")
        && env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("gnu");
    if mkl || env::var_os("CARGO_FEATURE_V4_PORTABLE").is_some() {
        println!("cargo:rustc-cfg=v4_inference");
    }
}
