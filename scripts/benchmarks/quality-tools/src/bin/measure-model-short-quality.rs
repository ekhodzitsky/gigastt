//! Measure frozen Golos short-form evidence for both model heads.
use gigastt_quality_tools::{run_measurement, short};

fn main() -> std::process::ExitCode {
    run_measurement(short::run)
}
