use std::{env, error::Error, io, path::PathBuf, process::Command};

fn configure_v4() {
    println!("cargo:rustc-check-cfg=cfg(v4_inference)");
    println!("cargo:rustc-check-cfg=cfg(v4_mkl_runtime)");
    let mkl = env::var_os("CARGO_FEATURE_V4_MKL").is_some()
        && env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux")
        && env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86_64")
        && env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("gnu");
    if mkl {
        println!("cargo:rustc-cfg=v4_mkl_runtime");
    }
    if mkl || env::var_os("CARGO_FEATURE_V4_PORTABLE").is_some() {
        println!("cargo:rustc-cfg=v4_inference");
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    println!("cargo:rerun-if-changed=build.rs");
    configure_v4();
    let is_macos = env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos");
    let needs_compiler_rt = env::var_os("CARGO_FEATURE_COREML").is_some()
        || env::var_os("CARGO_FEATURE_ANE").is_some()
        || env::var_os("CARGO_FEATURE_V4_PORTABLE").is_some();
    if !is_macos || !needs_compiler_rt {
        return Ok(());
    }

    // The static ORT archive contains CoreML availability checks even for
    // portable CPU builds. Rust's -nodefaultlibs omits their compiler-rt helper.
    // Ask the selected Xcode toolchain instead of hardcoding its version/path.
    println!("cargo:rerun-if-env-changed=DEVELOPER_DIR");
    println!("cargo:rerun-if-env-changed=PATH");
    let directory = clang_runtime_dir()?;
    link_clang_runtime(&directory)
}

fn clang_runtime_dir() -> Result<PathBuf, Box<dyn Error>> {
    let output = Command::new("xcrun")
        .args(["--sdk", "macosx", "clang", "--print-resource-dir"])
        .output()
        .map_err(|error| {
            io::Error::new(
                error.kind(),
                format!("CoreML compiler-rt discovery: {error}"),
            )
        })?;
    if !output.status.success() {
        return Err(io::Error::other(format!(
            "CoreML compiler-rt discovery failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        ))
        .into());
    }
    let resource = String::from_utf8(output.stdout)?;
    let resource = resource.trim();
    if resource.is_empty() || resource.contains(['\n', '\r']) {
        return Err(io::Error::other("CoreML clang returned an invalid resource directory").into());
    }
    Ok(PathBuf::from(resource).join("lib/darwin"))
}

fn link_clang_runtime(directory: &std::path::Path) -> Result<(), Box<dyn Error>> {
    let archive = directory.join("libclang_rt.osx.a");
    if !archive.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("CoreML compiler runtime missing: {}", archive.display()),
        )
        .into());
    }
    println!("cargo:rerun-if-changed={}", archive.display());
    println!("cargo:rustc-link-search=native={}", directory.display());
    println!("cargo:rustc-link-lib=static=clang_rt.osx");
    Ok(())
}
