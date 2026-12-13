//! Execute one native partition, then require exact complete terminal coverage.

use clap::{Parser, Subcommand};
use gigastt_feature_tools::shards;
use std::{env, path::PathBuf};

#[derive(Parser)]
#[command(about = "Execute one native partition, then require exact complete terminal coverage.")]
struct Args {
    #[command(subcommand)]
    command: Operation,
}

#[derive(Subcommand)]
enum Operation {
    Shard {
        #[arg(value_parser = clap::value_parser!(u32).range(1..=3))]
        partition: u32,
        receipt: PathBuf,
    },
    Aggregate {
        receipts: PathBuf,
    },
}

fn main() -> anyhow::Result<()> {
    match Args::parse().command {
        Operation::Shard { partition, receipt } => shards::run_shard(partition, &receipt),
        Operation::Aggregate { receipts } => {
            let result = shards::aggregate_directory(
                &receipts,
                &shards::current_scope()?,
                &env::var("MATRIX_RESULT").unwrap_or_default(),
            )?;
            println!(
                "POWERSET_AGGREGATE {}",
                String::from_utf8(shards::encode(&result)?)?.trim()
            );
            Ok(())
        }
    }
}
