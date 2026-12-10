//! Validate the concrete runtime import boundaries without Python.
use anyhow::{Result, bail};
use gigastt_check_tools::{repository_root, runtime_isolation::scan};

fn report(violations: &[String], error: &str, success: &str) -> Result<()> {
    if !violations.is_empty() {
        println!("{error}");
        for violation in violations {
            println!("{violation}");
        }
        bail!("runtime isolation failed");
    }
    println!("{success}");
    Ok(())
}

fn main() -> Result<()> {
    let findings = scan(&repository_root())?;
    report(
        &findings.ort,
        "ERROR: ort runtime leaks detected outside runtime/ort:",
        "OK: ort is isolated",
    )?;
    report(
        &findings.candle,
        "ERROR: candle_core/candle_nn used outside runtime/candle/:",
        "OK: candle is isolated",
    )?;
    report(
        &findings.objc2,
        "ERROR: objc2 (objc2/objc2_foundation/objc2_core_ml/...) used outside runtime/coreml/:",
        "OK: objc2 is isolated",
    )
}
