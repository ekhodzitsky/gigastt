//! Paired quality/casing and warm REST latency measurements.
use gigastt_quality_tools::{run_measurement, stitch};

fn main() -> std::process::ExitCode {
    run_measurement(stitch::run)
}
