//! Exercise the full schedule without measuring a live library.
use crate::{
    capture,
    paired::{self, Block, Row, Sample},
};
use std::cell::Cell;

#[test]
fn test_capture_preserves_every_scheduled_call_after_warmup() {
    let plan = paired::planned_blocks(0).unwrap();
    let warmed = Cell::new(false);
    let mut calls = plan
        .iter()
        .flat_map(|block| block.labels.bytes().map(move |label| (block, label)));
    let rows = capture::collect(
        &plan,
        || {
            warmed.set(true);
            Ok(())
        },
        |block, label| {
            assert!(warmed.get());
            let (expected, arm) = calls.next().unwrap();
            assert!(std::ptr::eq(expected, block));
            assert_eq!(arm, label);
            let (decode_calls, internal_work_calls) = paired::expected_counts(block, label)?;
            Ok(Sample {
                wall_ns: 7,
                thread_ns: 3,
                decode_calls,
                internal_work_calls,
            })
        },
    )
    .unwrap();
    assert_eq!(rows.len(), 3456);
    assert!(calls.next().is_none());
    for (block, row) in plan.iter().zip(&rows) {
        assert_row(block, row);
    }
}

fn assert_row(block: &Block, row: &Row) {
    assert_eq!(row.block, block.block);
    assert_eq!(row.contrast, block.contrast);
    assert_eq!(row.direction, block.direction);
    assert_eq!(row.length, block.length);
    assert_eq!(row.labels, block.labels);
    assert_eq!(row.samples.len(), 4);
    for (label, sample) in block.labels.bytes().zip(&row.samples) {
        assert_eq!(
            sample.decode_calls,
            paired::expected_counts(block, label).unwrap().0
        );
    }
}

#[test]
fn test_failed_sample_stops_without_a_partial_assessment() {
    let plan = paired::planned_blocks(0).unwrap();
    let mut attempts = 0;
    let result = capture::collect(
        &plan,
        || Ok(()),
        |_, _| {
            attempts += 1;
            anyhow::bail!("invalid count")
        },
    );
    assert!(result.is_err());
    assert_eq!(attempts, 1);
}
