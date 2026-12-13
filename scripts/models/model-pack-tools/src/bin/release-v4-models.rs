//! Authenticate an exact combined FP32 model release and publish only the complete checked draft.

use anyhow::Result;
use clap::{Args, Parser, Subcommand};
use gigastt_model_pack_tools::release::{
    Credentials, GithubDraft, ProductionChecks, PublishRequest, ReleaseRequest, ReleaseSource,
    gh_repository, publish_stage, verify_stage,
};
use std::path::PathBuf;

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    Verify {
        #[command(flatten)]
        common: Common,
    },
    Publish {
        #[command(flatten)]
        common: Common,
        #[arg(long)]
        dist: PathBuf,
    },
}

#[derive(Args)]
struct Common {
    #[arg(long)]
    tag: String,
    #[arg(long)]
    commit: String,
    #[arg(long)]
    manifest_sha256: String,
    #[arg(long)]
    receipt: PathBuf,
}

impl Common {
    fn request(&self) -> ReleaseRequest<'_> {
        ReleaseRequest {
            tag: &self.tag,
            commit: &self.commit,
            manifest_sha256: &self.manifest_sha256,
            receipt: &self.receipt,
        }
    }
}

fn repository_root() -> PathBuf {
    let manifest = std::env::var_os("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")));
    manifest.join("../../..")
}

fn run() -> Result<()> {
    let args = Cli::parse();
    let root = repository_root();
    let mut checks = ProductionChecks;
    match args.command {
        Command::Verify { common } => {
            let request = common.request();
            request.validate()?;
            let source = ReleaseSource::read(&root, &common.tag)?;
            let mut github = GithubDraft::new(gh_repository()?, common.tag.clone())?;
            verify_stage(&mut github, &mut checks, &source, &request)
        }
        Command::Publish { common, dist } => {
            let signing = Credentials::from_env()?;
            let request = common.request();
            request.validate()?;
            let source = ReleaseSource::read(&root, &common.tag)?;
            let mut github = GithubDraft::new(gh_repository()?, common.tag.clone())?;
            let request = PublishRequest {
                common: request,
                dist: &dist,
                signing: &signing,
            };
            publish_stage(&mut github, &mut checks, &source, &request)
        }
    }
}

fn main() {
    if let Err(error) = run() {
        eprintln!("Combined release validation failed: {error:#}");
        std::process::exit(1);
    }
}
