//! Select v4 targets and native linker inputs for the application.
use std::{env, path::Path, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rustc-check-cfg=cfg(v4_inference)");
    let mkl_target = env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux")
        && env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86_64")
        && env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("gnu");
    if env::var_os("CARGO_FEATURE_V4_PORTABLE").is_some()
        || (mkl_target && env::var_os("CARGO_FEATURE_V4_MKL").is_some())
    {
        println!("cargo:rustc-cfg=v4_inference");
    }
    if cfg!(target_os = "macos") && env::var("TARGET").as_deref() == Ok("aarch64-apple-darwin") {
        // Rust passes -nodefaultlibs, but ORT's Apple availability checks need compiler-rt.
        println!("cargo:rerun-if-env-changed=DEVELOPER_DIR");
        let query = "--print-file-name=libclang_rt.osx.a";
        let runtime = Command::new("xcrun")
            .args(["--sdk", "macosx", "clang", query])
            .output()
            .ok()
            .filter(|out| out.status.success())
            .and_then(|out| String::from_utf8(out.stdout).ok());
        let path = Path::new(runtime.as_deref().unwrap_or_default().trim());
        if path.is_absolute() && path.is_file() {
            println!("cargo:rerun-if-changed={}", path.display());
            println!("cargo:rustc-link-arg={}", path.display());
        } else {
            println!("cargo::error=Check xcode-select: clang cannot locate libclang_rt.osx.a");
        }
    }
}
