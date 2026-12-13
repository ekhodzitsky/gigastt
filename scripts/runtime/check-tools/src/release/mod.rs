//! Verify exact optional-v4 Linux GNU release binaries without model assets.

mod archive;
mod process;

use anyhow::{Context, Result, ensure};
pub use archive::extract_binary;
use process::Runner;
use std::{fs, path::Path};

const FEATURE_OFF: &str = "requires a GNU Linux x86-64 build with --features v4-mkl";

/// Check packaged application version, legacy defaults and local-only optional-v4 capabilities.
pub fn check_binary(binary: &Path, version: &str, work: &Path) -> Result<()> {
    let home = work.join("home");
    let model = work.join("empty-model");
    let runtime = work.join("empty-runtime");
    for path in [&home, &model, &runtime] {
        fs::create_dir(path)?;
    }
    let runner = Runner::new(binary, work, &home);
    check_version_and_legacy(&runner, version, &model)?;
    if at_least_224(version)? {
        check_offline_installers(&runner, work)?;
    }
    for (family, head) in [
        ("gigaam_v4", "rnnt"),
        ("gigaam_v4", "ctc"),
        ("gigaam_multilingual_v2", "rnnt"),
    ] {
        check_family(&runner, family, head, work)?;
    }
    println!(
        "Packaged Linux GNU x86-64: v3 default INT8 RNNT and explicit FP32 v4 capabilities verified without models"
    );
    Ok(())
}

fn check_version_and_legacy(runner: &Runner, version: &str, model: &Path) -> Result<()> {
    let actual = runner.run(&["--version"])?;
    ensure!(
        actual.success && actual.stdout.trim() == format!("gigastt {version}"),
        "Packaged application version mismatch"
    );
    let old = runner.run(&[
        "--offline",
        "download",
        "--model-dir",
        model.to_str().context("non-UTF8 model directory")?,
        "--skip-diarization",
    ])?;
    let legacy = old.combined();
    ensure!(
        !old.success
            && legacy.contains("offline mode")
            && legacy.contains("v3_rnnt_encoder_int8.onnx"),
        "Packaged default legacy INT8 RNNT selector changed"
    );
    Ok(())
}

fn at_least_224(version: &str) -> Result<bool> {
    let version = version.split('-').next().context("missing version")?;
    let components = version
        .split('.')
        .map(str::parse::<u32>)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(components.as_slice() >= &[2, 24, 0])
}

fn check_offline_installers(runner: &Runner, work: &Path) -> Result<()> {
    for (pack, option) in [
        ("gigaam-v4-rnnt-fp32-cpu-v1", "--archive"),
        ("gigaam-v4-ctc-fp32-cpu-v1", "--pack-index"),
    ] {
        let destination = work.join(pack);
        let result = runner.run(&[
            "--offline",
            "download",
            "--pack",
            pack,
            "--destination",
            destination.to_str().context("non-UTF8 destination")?,
        ])?;
        ensure!(
            !result.success
                && result
                    .stderr
                    .contains(&format!("Offline mode requires {option} FILE"))
                && matches!(fs::symlink_metadata(destination), Err(error) if error.kind() == std::io::ErrorKind::NotFound),
            "Packaged {pack} offline installer skipped its local input requirement"
        );
    }
    Ok(())
}

fn check_family(runner: &Runner, family: &str, head: &str, work: &Path) -> Result<()> {
    let missing = work.join("missing.wav");
    let model = work.join("empty-model");
    let runtime = work.join("empty-runtime");
    let mut args = [
        "--offline",
        "transcribe",
        missing.to_str().context("non-UTF8 input")?,
        "--model-dir",
        model.to_str().context("non-UTF8 model directory")?,
        "--model-family",
        family,
        "--model-head",
        head,
        "--model-precision",
        "fp32",
        "--transcript-style",
        "raw",
        "--v4-mkl-runtime-dir",
        runtime.to_str().context("non-UTF8 runtime directory")?,
    ];
    let result = runner.run(&args)?;
    let text = result.combined();
    ensure!(
        !result.success && !text.contains(FEATURE_OFF) && text.contains("model load error at"),
        "Packaged explicit v4 capability did not reach the local pack loader"
    );
    args[10] = "int8";
    let result = runner.run(&args)?;
    let text = result.combined();
    ensure!(
        !result.success && text.contains("fp32") && !text.contains("model load error at"),
        "Packaged unqualified v4 INT8 selection was not rejected"
    );
    Ok(())
}
