//! Reproduce frozen targeted seam capital changes.
use gigastt_quality_tools::{run_measurement, stitch};

fn main() -> std::process::ExitCode {
    run_measurement(stitch::reproduce)
}
