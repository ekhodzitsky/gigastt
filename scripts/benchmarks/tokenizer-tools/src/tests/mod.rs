//! Model-free fixtures for exact statistical and source receipt checks.
mod capture;
mod estimator;
mod provenance;
mod reports;
mod resources;
mod source;

use crate::paired::{self, Row, Sample};

fn synthetic(revision: u64, varying: bool) -> Vec<Row> {
    paired::planned_blocks(0)
        .unwrap()
        .into_iter()
        .map(|block| {
            let perturbed = match block.contrast {
                "same_pointer" | "duplicate" => 1000,
                "revision" => revision,
                "near" => 1084,
                "subthreshold" => 1031,
                "strong" => 1250,
                _ => unreachable!(),
            };
            let samples = sample_rows(&block, perturbed, varying);
            Row {
                block: block.block,
                contrast: block.contrast.into(),
                direction: block.direction.into(),
                length: block.length,
                labels: block.labels.into(),
                samples,
            }
        })
        .collect()
}

fn sample_rows(block: &paired::Block, perturbed: u64, varying: bool) -> Vec<Sample> {
    block
        .labels
        .bytes()
        .enumerate()
        .map(|(index, label)| {
            let mut value = if paired::arm_is_perturbed(label, block.direction).unwrap() {
                perturbed
            } else {
                1000
            };
            if varying {
                value += u64::from(block.block % 13) + index as u64;
            }
            let (api, internal) = paired::expected_counts(block, label).unwrap();
            Sample {
                wall_ns: value,
                thread_ns: value,
                decode_calls: api,
                internal_work_calls: internal,
            }
        })
        .collect()
}
