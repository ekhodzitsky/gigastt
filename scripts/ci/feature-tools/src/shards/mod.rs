//! Execute one reviewed native partition and aggregate physical coverage receipts.

mod aggregate;
mod plan;
mod receipt;
mod scope;

pub use aggregate::{aggregate, aggregate_directory};
use anyhow::{Result, ensure};
pub use plan::{inventory_identity, parse_inventory, progress_rows, select_inventory, select_with};
pub use receipt::{
    Aggregate, Command, Identity, Mode, Plan, Receipt, Row, Scope, Toolchain, command_identity,
    decode, encode, expected_witnesses, receipt_name, validate_receipt,
};
pub use scope::current_scope;
use std::{
    fs::OpenOptions,
    io::{self, Write},
    path::Path,
};

pub const PARTITIONS: [u32; 3] = [1, 2, 3];
pub const RECEIPT: &str = "feature-powerset-receipt.json";

/// Complete witnesses before running the selected partition. Any failed child is fatal.
pub fn execute_checks(
    witnesses: &[Command],
    mut execute: impl FnMut(&[&str]) -> Result<()>,
    partition_run: impl FnOnce() -> Result<Vec<Row>>,
) -> Result<Vec<Row>> {
    for command in witnesses {
        execute(&command.iter().map(String::as_str).collect::<Vec<_>>())?;
    }
    partition_run()
}

fn write_receipt(path: &Path, receipt: &Receipt) -> Result<()> {
    let body = encode(receipt)?;
    decode::<Receipt>(&body)?;
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(&body)?;
    println!(
        "Verified partition {}: {}, {} native checks, {} alias witnesses, receipt SHA-256 {}",
        receipt.partition,
        receipt.mode,
        receipt.rows.len(),
        receipt.witnesses.len(),
        crate::digest(&body)
    );
    io::stdout().flush()?;
    Ok(())
}

/// Run witnesses and the selected native partition. Never emits a receipt when any step fails.
pub fn run_shard(partition: u32, path: &Path) -> Result<()> {
    ensure!(PARTITIONS.contains(&partition), "invalid partition");
    let scope = current_scope()?;
    let tools = scope::toolchain()?;
    let (mode, command, raw) = select_inventory()?;
    let plan = parse_inventory(&raw, &crate::proof::workspace_manifests()?)?;
    let witnesses = expected_witnesses(mode, partition);
    let rows = execute_checks(&witnesses, crate::run, || {
        plan::run_partition(command, partition, &plan)
    })?;
    ensure!(
        current_scope()? == scope && scope::toolchain()? == tools,
        "source or toolchain changed during partition"
    );
    let receipt = Receipt {
        scope: scope.clone(),
        partition,
        mode,
        toolchain: tools,
        inventory: inventory_identity(&plan)?,
        rows,
        witnesses,
    };
    validate_receipt(&receipt, &scope, partition)?;
    write_receipt(path, &receipt)
}
