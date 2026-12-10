//! Build, install, or explicitly download the pinned GigaAM v4 RNNT FP32 CPU archive.

use anyhow::Result;
use clap::{Args, Parser, Subcommand};
use gigastt_model_pack_tools::{
    cli::{SignatureArgs, argument_error, installer_root, parse_digest, verification},
    download::offline_requested,
    rnnt::{CATALOGUE_NAME, build_bundle, download_bundle, install_archive, qualified_plan},
};
use std::path::PathBuf;

#[derive(Parser)]
struct Cli {
    #[arg(long)]
    offline: bool,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    Build {
        #[arg(long)]
        file_dir: PathBuf,
        #[arg(long)]
        stream_dir: PathBuf,
        #[arg(long)]
        output_dir: PathBuf,
    },
    Install {
        #[arg(long)]
        archive: PathBuf,
        #[command(flatten)]
        request: Request,
    },
    Download {
        #[arg(long)]
        url: String,
        #[command(flatten)]
        request: Request,
    },
}

#[derive(Args)]
struct Request {
    #[arg(long, value_parser = parse_digest)]
    sha256: String,
    #[arg(long)]
    destination: PathBuf,
    #[command(flatten)]
    signature: SignatureArgs,
}

fn main() -> Result<()> {
    let args = Cli::parse();
    if matches!(args.command, Command::Download { .. }) && offline_requested(args.offline) {
        argument_error::<Cli>("Offline mode forbids download; use install --archive instead");
    }
    let catalogue = installer_root().join(CATALOGUE_NAME);
    let result = match args.command {
        Command::Build {
            file_dir,
            stream_dir,
            output_dir,
        } => build_bundle(
            &qualified_plan(&catalogue)?,
            &file_dir,
            &stream_dir,
            &output_dir,
        )?,
        Command::Install { archive, request } => {
            let signature = request.signature.validate::<Cli>();
            let plan = qualified_plan(&catalogue)?;
            install_archive(
                &archive,
                &request.destination,
                &plan.members,
                &verification(&request.sha256, &signature),
            )?
        }
        Command::Download { url, request } => {
            let signature = request.signature.validate::<Cli>();
            download_bundle(
                &qualified_plan(&catalogue)?,
                &url,
                &request.destination,
                &verification(&request.sha256, &signature),
            )?
        }
    };
    println!("{}", result.display());
    Ok(())
}
