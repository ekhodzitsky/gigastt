//! Allocate all timing records before warmup. Keep allocation by the tokenizer
//! itself inside the timed workload, including every control invocation.
use crate::paired::{Block, Row, Sample};
use anyhow::Result;

pub(crate) fn collect(
    plan: &[Block],
    warmup: impl FnOnce() -> Result<()>,
    mut sample: impl FnMut(&Block, u8) -> Result<Sample>,
) -> Result<Vec<Row>> {
    let mut rows: Vec<_> = plan
        .iter()
        .map(|block| Row {
            block: block.block,
            contrast: block.contrast.to_owned(),
            direction: block.direction.to_owned(),
            length: block.length,
            labels: block.labels.to_owned(),
            samples: Vec::with_capacity(block.labels.len()),
        })
        .collect();
    warmup()?;
    for (row, block) in rows.iter_mut().zip(plan) {
        for label in block.labels.bytes() {
            row.samples.push(sample(block, label)?);
        }
    }
    Ok(rows)
}
