//! Balanced one-job CPU/resource comparison on pinned multilingual inputs.
use gigastt_quality_tools::{resources, run_measurement};

fn main() -> std::process::ExitCode {
    run_measurement(resources::run)
}
