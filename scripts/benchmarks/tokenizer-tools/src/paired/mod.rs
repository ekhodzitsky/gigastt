//! Freeze the exact paired arithmetic comparison schedule and raw schema.
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

pub mod estimator;
pub(crate) mod rng;
pub use estimator::{canonical_interval, decision, describe_cycles, ratio_interval};

pub const LENGTHS: [u32; 2] = [64, 1024];
pub const BLOCKS: usize = 144;
pub const PROTOCOL: &str = "production-tokenizer-comparison-v2";
pub const CONTRASTS: [&str; 6] = [
    "same_pointer",
    "duplicate",
    "revision",
    "near",
    "subthreshold",
    "strong",
];
pub const DIRECTIONS: [&str; 2] = ["forward", "reverse"];
pub const METRICS: [&str; 2] = ["wall_ns", "thread_ns"];

#[derive(Clone, Debug)]
pub struct Block {
    pub block: u32,
    pub contrast: &'static str,
    pub direction: &'static str,
    pub length: u32,
    pub labels: &'static str,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sample {
    pub wall_ns: u64,
    pub thread_ns: u64,
    pub decode_calls: u64,
    pub internal_work_calls: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Row {
    pub block: u32,
    pub contrast: String,
    pub direction: String,
    pub length: u32,
    pub labels: String,
    pub samples: Vec<Sample>,
}

#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd)]
pub struct Cell {
    pub contrast: &'static str,
    pub direction: &'static str,
    pub length: u32,
    pub metric: &'static str,
}

impl Cell {
    fn name(&self) -> String {
        format!(
            "{}/{}/{}/{}",
            self.contrast, self.direction, self.length, self.metric
        )
    }
}

pub fn batch(length: u32) -> Result<u32> {
    match length {
        64 => Ok(4032),
        1024 => Ok(288),
        _ => anyhow::bail!("invalid length"),
    }
}

pub fn extra_every(contrast: &str) -> Result<u32> {
    match contrast {
        "same_pointer" | "duplicate" | "revision" => Ok(0),
        "near" => Ok(12),
        "subthreshold" => Ok(32),
        "strong" => Ok(4),
        _ => anyhow::bail!("invalid contrast"),
    }
}

pub fn arm_is_perturbed(label: u8, direction: &str) -> Result<bool> {
    ensure!(matches!(label, b'A' | b'B'), "invalid arm");
    match direction {
        "forward" => Ok(label == b'B'),
        "reverse" => Ok(label == b'A'),
        _ => anyhow::bail!("invalid direction"),
    }
}

pub fn expected_counts(block: &Block, label: u8) -> Result<(u64, u64)> {
    let baseline = u64::from(batch(block.length)?);
    let extra = if arm_is_perturbed(label, block.direction)? {
        u64::from(extra_every(block.contrast)?)
    } else {
        0
    };
    let calls = baseline + baseline.checked_div(extra).unwrap_or(0);
    Ok((calls, calls))
}

pub fn planned_blocks(vm: u32) -> Result<Vec<Block>> {
    ensure!(matches!(vm, 0 | 1), "invalid VM");
    let mut plan = Vec::with_capacity(BLOCKS * 24);
    for block in 0..BLOCKS {
        let mut contrasts = CONTRASTS;
        contrasts.rotate_left(block % CONTRASTS.len());
        if vm == 1 {
            contrasts.reverse();
        }
        let mut dirs = DIRECTIONS;
        let mut lengths = LENGTHS;
        let labels = if (block + vm as usize).is_multiple_of(2) {
            "ABBA"
        } else {
            dirs.reverse();
            lengths.reverse();
            "BAAB"
        };
        for contrast in contrasts {
            for direction in dirs {
                for length in lengths {
                    plan.push(Block {
                        block: block as u32,
                        contrast,
                        direction,
                        length,
                        labels,
                    });
                }
            }
        }
    }
    Ok(plan)
}

pub fn cell_seed(vm: u32, cell: &Cell) -> u64 {
    let text = format!("hosted-tokenizer-ratio-v1/{vm}/{}", cell.name());
    let digest = Sha256::digest(text.as_bytes());
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&digest[..8]);
    u64::from_be_bytes(bytes)
}

fn block_pairs(block: &Block, row: &Row) -> Result<[estimator::Pair; 2]> {
    ensure!(
        row.block == block.block
            && row.contrast == block.contrast
            && row.direction == block.direction
            && row.length == block.length
            && row.labels == block.labels,
        "wrong block direction/order/identity"
    );
    ensure!(row.samples.len() == 4, "missing or extra sample rows");
    let mut sums = [[0u128; 2]; 2];
    for (label, sample) in block.labels.bytes().zip(&row.samples) {
        ensure!(
            sample.wall_ns > 0
                && sample.thread_ns > 0
                && sample.decode_calls > 0
                && sample.internal_work_calls > 0,
            "nonpositive or noninteger sample value"
        );
        ensure!(
            (sample.decode_calls, sample.internal_work_calls) == expected_counts(block, label)?,
            "wrong exact work counts"
        );
        let offset = if label == b'A' { 0 } else { 1 };
        sums[0][offset] += u128::from(sample.wall_ns);
        sums[1][offset] += u128::from(sample.thread_ns);
    }
    Ok(sums.map(|[a, b]| (a, b)))
}

fn grouped(vm: u32, rows: &[Row]) -> Result<BTreeMap<Cell, Vec<estimator::Pair>>> {
    let plan = planned_blocks(vm)?;
    ensure!(rows.len() == plan.len(), "missing or extra block rows");
    let mut grouped = BTreeMap::new();
    for (block, row) in plan.iter().zip(rows) {
        for (metric, pair) in METRICS.into_iter().zip(block_pairs(block, row)?) {
            let cell = Cell {
                contrast: block.contrast,
                direction: block.direction,
                length: block.length,
                metric,
            };
            grouped.entry(cell).or_insert_with(Vec::new).push(pair);
        }
    }
    Ok(grouped)
}

pub fn assess(vm: u32, rows: &[Row]) -> Result<Value> {
    let grouped = grouped(vm, rows)?;
    let mut results = BTreeMap::new();
    let mut diagnostics = BTreeMap::new();
    let mut invalid = Vec::new();
    for contrast in CONTRASTS {
        for direction in DIRECTIONS {
            for length in LENGTHS {
                for metric in METRICS {
                    let cell = Cell {
                        contrast,
                        direction,
                        length,
                        metric,
                    };
                    let pairs = grouped.get(&cell).context("missing comparison cell")?;
                    let raw = ratio_interval(pairs, cell_seed(vm, &cell))?;
                    let canonical = canonical_interval(raw, direction)?;
                    let accepted = decision(contrast, canonical)?;
                    let name = cell.name();
                    results.insert(
                        name.clone(),
                        json!({"raw_ratio":raw,"canonical_ratio":canonical,"accepted":accepted}),
                    );
                    diagnostics.insert(name.clone(), describe_cycles(pairs, direction)?);
                    if !accepted {
                        invalid.push(name);
                    }
                }
            }
        }
    }
    ensure!(results.len() == 48, "incomplete comparison matrix");
    Ok(
        json!({"vm_slot":vm,"method":"paired arithmetic ratio of means","results":results,
        "serial_diagnostics":diagnostics,"invalid_controls":invalid,"control_pass":invalid.is_empty(),
        "qualification":PROTOCOL,"blocks_per_cell":BLOCKS}),
    )
}

pub fn schedule_budget() -> Result<(u64, u64, u64)> {
    let (mut samples, mut api, mut internal) = (0, 0, 0);
    for block in planned_blocks(0)? {
        for label in block.labels.bytes() {
            let (calls, work) = expected_counts(&block, label)?;
            samples += 1;
            api += calls;
            internal += work;
        }
    }
    Ok((samples, api, internal))
}
