//! Exact schedule, Python PRNG stream, and estimator parity tests.
use crate::paired::{
    self,
    estimator::{canonical_interval, decision, describe_cycles, ratio_interval},
    rng::PythonRandom,
};
use std::collections::BTreeMap;

#[test]
fn test_python_integer_seed_and_rejection_draw_sequence() {
    let expected = [
        (
            0,
            [
                98, 107, 10, 66, 130, 124, 103, 77, 122, 91, 55, 129, 35, 72, 35, 24,
            ],
        ),
        (
            1,
            [
                34, 16, 65, 30, 126, 115, 120, 97, 53, 24, 124, 7, 99, 110, 0, 114,
            ],
        ),
        (
            12345678987654321,
            [
                123, 40, 50, 35, 89, 62, 67, 45, 2, 48, 9, 68, 85, 102, 31, 26,
            ],
        ),
        (
            u64::MAX,
            [
                5, 63, 86, 54, 116, 24, 94, 13, 49, 136, 120, 20, 84, 123, 67, 71,
            ],
        ),
    ];
    for (seed, values) in expected {
        let mut rng = PythonRandom::new(seed);
        let actual = std::array::from_fn::<_, 16, _>(|_| rng.block());
        assert_eq!(actual, values);
    }
}

#[test]
fn test_schedule_counts_and_control_semantics() {
    assert_eq!(
        paired::schedule_budget().unwrap(),
        (13824, 30767040, 30767040)
    );
    let mut count = BTreeMap::new();
    for block in paired::planned_blocks(0).unwrap() {
        *count
            .entry((block.contrast, block.direction, block.length, block.labels))
            .or_insert(0) += 1;
    }
    assert_eq!(count.len(), 48);
    assert!(count.values().all(|v| *v == 72));
    assert!(decision("revision", [-0.2, -0.1, -0.05]).unwrap());
    assert!(decision("revision", [0.05, 0.06, 0.07]).unwrap());
    assert!(!decision("revision", [0.05001, 0.06, 0.07]).unwrap());
    assert!(!decision("same_pointer", [-0.06, 0.0, 0.01]).unwrap());
    assert!(!decision("near", [0.05, 0.08, 0.09]).unwrap());
    assert!(!decision("subthreshold", [0.001, 0.03, 0.05001]).unwrap());
}

#[test]
fn test_arithmetic_ratio_and_reverse() {
    let values = [(1, 2), (100, 101)].repeat(72);
    let result = ratio_interval(&values, 1).unwrap();
    assert_eq!(result[1], 103.0 / 101.0 - 1.0);
    let raw = ratio_interval(&[(1084, 1000); 144], 4).unwrap();
    assert!((canonical_interval(raw, "reverse").unwrap()[1] - 0.084).abs() < 1e-12);
    let pairs = (1..=144).map(|i| (i, 2 * i)).collect::<Vec<_>>();
    assert_eq!(ratio_interval(&pairs, 2).unwrap(), [1.0; 3]);
    for invalid in [f64::NAN, f64::INFINITY, -1.0] {
        assert!(decision("revision", [invalid, 0.0, 0.05]).is_err());
    }
    assert!(ratio_interval(&[(1, 2); 143], 0).is_err());
}

#[test]
fn test_constant_interval_requires_complete_identical_positive_blocks() {
    assert!(ratio_interval(&[(0, 1); 144], 1).is_err());
    let mut pairs = [(1, 1); 144];
    assert_eq!(ratio_interval(&pairs, 1).unwrap(), [0.0; 3]);
    pairs[143] = (1, 145);
    let [lower, mean, upper] = ratio_interval(&pairs, 1).unwrap();
    assert_eq!([lower, mean], [0.0, 1.0]);
    assert!(upper > mean);
}

#[test]
fn test_descriptive_serial_diagnostics() {
    let flat = describe_cycles(&[(1000, 1031); 144], "forward").unwrap();
    assert!(flat["lag_one_autocorrelation"].is_null());
    assert_eq!(
        flat["quarter_ratios"],
        serde_json::json!(vec![1031.0 / 1000.0 - 1.0; 4])
    );
    assert_eq!(flat["cycle_ratio_sample_sd"], 0.0);
    let pairs = (0..144).map(|i| (1000, 1000 + i)).collect::<Vec<_>>();
    let actual = describe_cycles(&pairs, "forward").unwrap();
    assert!(actual["lag_one_autocorrelation"].as_f64().unwrap() > 0.9);
    let quarters = actual["quarter_ratios"].as_array().unwrap();
    assert!(
        quarters
            .windows(2)
            .all(|pair| pair[0].as_f64().unwrap() <= pair[1].as_f64().unwrap())
    );
    let reversed = pairs.into_iter().map(|(a, b)| (b, a)).collect::<Vec<_>>();
    assert_eq!(actual, describe_cycles(&reversed, "reverse").unwrap());
}

#[test]
fn test_strict_raw_schema_and_counts() {
    let rows = super::synthetic(900, false);
    assert!(paired::assess(0, &rows[..rows.len() - 1]).is_err());
    let mut altered = rows.clone();
    altered.rotate_left(1);
    assert!(paired::assess(0, &altered).is_err());
    for (key, value) in [
        ("wall_ns", serde_json::json!(true)),
        ("unexpected", serde_json::json!(1)),
    ] {
        let mut row = serde_json::to_value(&rows[0]).unwrap();
        row["samples"][0][key] = value;
        assert!(serde_json::from_value::<paired::Row>(row).is_err());
    }
    for key in ["thread_ns", "decode_calls", "internal_work_calls"] {
        let mut altered = rows.clone();
        let sample = &mut altered[0].samples[0];
        match key {
            "thread_ns" => sample.thread_ns = 0,
            "decode_calls" => sample.decode_calls = 1,
            "internal_work_calls" => sample.internal_work_calls = 1,
            _ => unreachable!(),
        }
        assert!(paired::assess(0, &altered).is_err());
    }
    let mut altered = rows;
    altered[0].direction = "reverse".into();
    assert!(paired::assess(0, &altered).is_err());
}

#[test]
fn test_full_nonuniform_assessment_matches_cpython_golden() {
    let expected: serde_json::Value =
        serde_json::from_str(include_str!("../../tests/python-assessment.json")).unwrap();
    let actual = paired::assess(0, &super::synthetic(900, true)).unwrap();
    if actual != expected {
        for section in ["results", "serial_diagnostics"] {
            for (cell, value) in actual[section].as_object().unwrap() {
                assert_eq!(*value, expected[section][cell], "{section}/{cell}");
            }
        }
    }
    assert_eq!(actual, expected);
}

#[test]
fn test_independent_oracle_matches_frozen_output_pins() {
    let pins = crate::receipts::output_pins();
    for length in paired::LENGTHS {
        let output = crate::oracle::oracle(length);
        assert_eq!(
            pins[length.to_string()],
            serde_json::json!({"bytes":output.len(),"sha256":crate::digest(&output)})
        );
    }
    for (case, ids) in crate::oracle::EDGE_IDS.into_iter().enumerate() {
        let output = crate::oracle::oracle_ids(ids);
        assert_eq!(
            pins[format!("edge-{case}")],
            serde_json::json!({"bytes":output.len(),"sha256":crate::digest(&output)})
        );
    }
}
