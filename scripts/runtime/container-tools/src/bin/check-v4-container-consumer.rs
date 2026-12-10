//! Qualify one exact v4 REST and native WS fixture over loopback.
use anyhow::Result;
use clap::Parser;
use gigastt_container_tools::consumer::{self, Profile};
use std::path::PathBuf;

#[derive(Parser)]
#[command(about = "One bounded v4 REST and native WebSocket smoke on the pinned Golos fixture")]
struct Args {
    /// HTTP loopback URL with an explicit port.
    base: String,
    fixture: PathBuf,
    #[arg(long, value_enum, default_value = "rnnt")]
    profile: Profile,
}

fn main() -> Result<()> {
    let args = Args::parse();
    consumer::run(&args.base, &args.fixture, args.profile)
}
