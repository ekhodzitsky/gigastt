//! Deliver exactly qualified supplemental GigaAM FP32 CPU packs in bounded volumes.

use anyhow::Result;
use clap::{Args, Parser, Subcommand};
use gigastt_model_pack_tools::{
    cli::{SignatureArgs, argument_error, installer_root, parse_digest, verification},
    download::offline_requested,
    supplemental::{
        Index, Plan, build_bundle, catalogue_plan, download_bundle, install_bundle,
        reproduce_bundle, source_paths,
    },
};
use std::path::{Path, PathBuf};

#[derive(Parser)]
struct Cli {
    #[arg(long)]
    offline: bool,
    #[arg(long)]
    bundle: String,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Print the exact trusted volume plan and total installed bytes.
    Inspect,
    Build {
        #[command(flatten)]
        sources: SourceDirs,
        #[arg(long)]
        output_dir: PathBuf,
    },
    Reproduce {
        #[command(flatten)]
        sources: SourceDirs,
        #[arg(long)]
        index: PathBuf,
        #[arg(long, value_parser = parse_digest)]
        index_sha256: String,
    },
    Install {
        #[arg(long)]
        index: PathBuf,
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
struct SourceDirs {
    #[arg(long)]
    file_dir: Option<PathBuf>,
    #[arg(long)]
    native_dir: Option<PathBuf>,
    #[arg(long)]
    sidecar_dir: Option<PathBuf>,
}

impl SourceDirs {
    fn paths(&self, plan: &Plan) -> Result<gigastt_model_pack_tools::archive::Sources> {
        source_paths(
            plan,
            self.file_dir.as_deref(),
            self.native_dir.as_deref(),
            self.sidecar_dir.as_deref(),
        )
    }
}

#[derive(Args)]
struct Request {
    #[arg(long, value_parser = parse_digest)]
    index_sha256: String,
    #[arg(long)]
    destination: PathBuf,
    #[command(flatten)]
    signature: SignatureArgs,
}

fn main() -> Result<()> {
    let args = Cli::parse();
    if matches!(args.command, Command::Download { .. }) && offline_requested(args.offline) {
        argument_error::<Cli>("Offline mode forbids download; use install --index");
    }
    let root = installer_root().join("gigaam-v4-supplemental-fp32-v1");
    execute(args, &root)
}

fn execute(args: Cli, root: &Path) -> Result<()> {
    match args.command {
        Command::Inspect => {
            let plan = catalogue_plan(&args.bundle, root)?;
            print_inspection(&plan);
        }
        Command::Build {
            sources,
            output_dir,
        } => {
            let plan = catalogue_plan(&args.bundle, root)?;
            println!(
                "{}",
                build_bundle(&plan, &sources.paths(&plan)?, &output_dir)?.display()
            );
        }
        Command::Reproduce {
            sources,
            index,
            index_sha256,
        } => {
            let plan = catalogue_plan(&args.bundle, root)?;
            print_replayed(&reproduce_bundle(
                &plan,
                &sources.paths(&plan)?,
                &index,
                &index_sha256,
            )?);
        }
        Command::Install { index, request } => {
            install_selected(&args.bundle, root, &index, request)?
        }
        Command::Download { url, request } => download_selected(&args.bundle, root, &url, request)?,
    }
    Ok(())
}

fn install_selected(bundle: &str, root: &Path, index: &Path, request: Request) -> Result<()> {
    let signature = request.signature.validate::<Cli>();
    let plan = catalogue_plan(bundle, root)?;
    let pin = verification(&request.index_sha256, &signature);
    println!(
        "{}",
        install_bundle(&plan, index, &request.destination, &pin)?.display()
    );
    Ok(())
}

fn download_selected(bundle: &str, root: &Path, url: &str, request: Request) -> Result<()> {
    let signature = request.signature.validate::<Cli>();
    let plan = catalogue_plan(bundle, root)?;
    let pin = verification(&request.index_sha256, &signature);
    println!(
        "{}",
        download_bundle(&plan, url, &request.destination, &pin)?.display()
    );
    Ok(())
}

fn print_replayed(index: &Index) {
    // Preserve the old CLI's displayed canonical index representation.
    let rows = index
        .volumes
        .iter()
        .map(|row| {
            format!(
                "{{'bytes': {}, 'name': '{}', 'sha256': '{}'}}",
                row.bytes, row.name, row.sha256
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    println!(
        "{{'bundle': '{}', 'schema': {}, 'trusted_plan_sha256': '{}', 'volumes': [{}]}}",
        index.bundle, index.schema, index.trusted_plan_sha256, rows
    );
}

fn print_inspection(plan: &Plan) {
    let entries: std::collections::BTreeMap<_, _> = plan
        .volumes
        .iter()
        .flat_map(|volume| volume.members.values())
        .map(|member| (&member.destination, member.payload.size))
        .collect();
    let installed_bytes: u64 = entries.values().sum();
    let volumes: Vec<_> = plan.volumes.iter().map(|volume| &volume.name).collect();
    println!(
        "{}",
        serde_json::json!({"bundle":plan.bundle,"trusted_plan_sha256":plan.trusted_plan_sha256,
        "installed_bytes":installed_bytes,"volumes":volumes})
    );
}
