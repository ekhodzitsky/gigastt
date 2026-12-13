//! Require the exact partition receipt layout and full terminal native coverage.

use super::{
    PARTITIONS, RECEIPT,
    receipt::{
        Aggregate, Receipt, Scope, command_identity, decode, receipt_name, validate_file_size,
        validate_receipt,
    },
};
use anyhow::{Result, ensure};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

/// Combine only same-scope receipts, verifying their ordered command identity.
pub fn aggregate(
    receipts: &BTreeMap<u32, Vec<u8>>,
    scope: &Scope,
    matrix_result: &str,
) -> Result<Aggregate> {
    ensure!(matrix_result == "success", "unsuccessful feature matrix");
    ensure!(
        receipts.keys().copied().collect::<Vec<_>>() == PARTITIONS,
        "missing or extra partition receipts"
    );
    let mut values: Vec<Receipt> = Vec::new();
    for part in PARTITIONS {
        let value: Receipt = decode(&receipts[&part])?;
        validate_receipt(&value, scope, part)?;
        values.push(value);
    }
    let first = &values[0];
    verify_coverage(&values)?;
    let count = first.inventory.count;
    Ok(Aggregate {
        count,
        sha256: first.inventory.sha256.clone(),
        mode: first.mode,
        witnesses: values.iter().map(|value| value.witnesses.len()).sum(),
        scope: scope.clone(),
        receipt_sha256: receipts
            .iter()
            .map(|(part, body)| (*part, crate::digest(body)))
            .collect(),
    })
}

fn verify_coverage(values: &[Receipt]) -> Result<()> {
    let first = &values[0];
    ensure!(
        values.iter().all(|value| value.mode == first.mode
            && value.toolchain == first.toolchain
            && value.inventory == first.inventory),
        "mixed native inventory, alias proof mode or toolchain"
    );
    let rows: Vec<_> = values.iter().flat_map(|value| &value.rows).collect();
    let count = first.inventory.count;
    ensure!(
        rows.len() == count
            && rows
                .iter()
                .enumerate()
                .all(|(offset, row)| row.0 == offset + 1),
        "partition indices do not cover the exact ordered native inventory"
    );
    let commands: Vec<_> = rows.iter().map(|row| row.1.clone()).collect();
    ensure!(
        commands.iter().collect::<BTreeSet<_>>().len() == count
            && command_identity(&commands)? == first.inventory,
        "native command coverage differs"
    );
    Ok(())
}

fn entry_names(path: &Path) -> Result<BTreeSet<String>> {
    let mut names = BTreeSet::new();
    for entry in fs::read_dir(path)? {
        let name = entry?
            .file_name()
            .into_string()
            .map_err(|_| anyhow::anyhow!("non-UTF8 receipt pathname"))?;
        names.insert(name);
    }
    Ok(names)
}

fn read_receipt(directory: &Path) -> Result<Vec<u8>> {
    ensure!(
        fs::symlink_metadata(directory)?.is_dir()
            && entry_names(directory)? == BTreeSet::from([RECEIPT.to_owned()]),
        "invalid partition receipt file"
    );
    let path = directory.join(RECEIPT);
    let metadata = fs::symlink_metadata(&path)?;
    ensure!(metadata.is_file(), "invalid partition receipt file");
    validate_file_size(metadata.len())?;
    Ok(fs::read(path)?)
}

/// Require exact same-attempt artifact names and single regular receipt per directory.
pub fn aggregate_directory(root: &Path, scope: &Scope, matrix_result: &str) -> Result<Aggregate> {
    ensure!(
        fs::symlink_metadata(root).is_ok_and(|metadata| metadata.is_dir()),
        "missing receipt directory"
    );
    let names: BTreeMap<_, _> = PARTITIONS
        .iter()
        .map(|part| (receipt_name(scope, *part), *part))
        .collect();
    ensure!(
        entry_names(root)? == names.keys().cloned().collect(),
        "unexpected partition receipt directories"
    );
    let mut receipts = BTreeMap::new();
    for (name, part) in names {
        receipts.insert(part, read_receipt(&root.join(name))?);
    }
    aggregate(&receipts, scope, matrix_result)
}
