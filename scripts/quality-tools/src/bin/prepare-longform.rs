//! Download and verify frozen long-form corpus for model publication.
use clap::Parser;
use gigastt_quality_tools::{
    LONG_MANIFEST,
    prepare::{self, Manifest, Network},
    read_json, repository_root,
};
use std::{path::PathBuf, process::ExitCode};

#[derive(Parser)]
struct Options {
    #[arg(long)]
    audio: PathBuf,
}

fn main() -> ExitCode {
    let options = Options::parse();
    let result = repository_root().and_then(|root| {
        let manifest: Manifest = read_json(&root.join(LONG_MANIFEST))?;
        prepare::prepare(&options.audio, &manifest, &mut Network::default())
    });
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error:#}");
            ExitCode::FAILURE
        }
    }
}
