//! Validate exact pre/post output, session provenance and raw assessment receipts.
use crate::{
    identity::file_record,
    paired::{self, Row},
    receipts::{output_pins, validate_outputs, validate_session},
    sha, write_json,
};
use serde_json::{Value, json};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

struct Fixture {
    directory: tempfile::TempDir,
    paths: [PathBuf; 3],
    addresses: [u64; 3],
    header: Value,
    before: Vec<Value>,
    rows: Vec<Row>,
    result: Value,
}

impl Fixture {
    fn new() -> Self {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().canonicalize().unwrap();
        let paths = ["base.so", "duplicate.so", "candidate.so"].map(|name| root.join(name));
        for (index, path) in paths.iter().enumerate() {
            fs::write(
                path,
                if index == 2 {
                    b"candidate".as_slice()
                } else {
                    b"base".as_slice()
                },
            )
            .unwrap();
        }
        let addresses = [1, 2, 3];
        let header = json!({"protocol":paired::PROTOCOL,"blocks_per_cell":paired::BLOCKS,"vm_slot":0,
            "cpu":1,"allowed_cpus":[1,2],"library_addresses":addresses,
            "base_sha":sha(&paths[0]).unwrap(),"candidate_sha":sha(&paths[2]).unwrap()});
        let mut before = Vec::new();
        for (index, role) in ["base", "duplicate", "candidate"].into_iter().enumerate() {
            let mut row = file_record(&paths[index]).unwrap();
            row["role"] = json!(role);
            row["address"] = json!(addresses[index]);
            row["outputs"] = output_pins();
            before.push(row);
        }
        let rows = super::synthetic(900, false);
        let result = paired::assess(0, &rows).unwrap();
        Self {
            directory,
            paths,
            addresses,
            header,
            before,
            rows,
            result,
        }
    }

    fn root(&self) -> &Path {
        self.directory.path()
    }

    fn write_session(&self, header: &Value, rows: &[Row], assessment: &Value) {
        let mut writer = fs::File::create(self.root().join("session.jsonl")).unwrap();
        writeln!(writer, "{header}").unwrap();
        for row in rows {
            writeln!(writer, "{}", serde_json::to_string(row).unwrap()).unwrap();
        }
        writeln!(writer, "{assessment}").unwrap();
    }

    fn validate(&self) -> anyhow::Result<Value> {
        validate_session(self.root(), &self.paths, &self.addresses)
    }

    fn output_receipt(&self) -> Value {
        json!({"vm_slot":0,"mode":"timed","before":self.before,"after":self.before})
    }

    fn write_outputs(&self, receipt: &Value) {
        write_json(&self.root().join("output-verification.json"), receipt).unwrap();
    }
}

#[test]
fn test_exact_speedup_and_regression_gate() {
    let fixture = Fixture::new();
    assert_eq!(fixture.result["control_pass"], true);
    fixture.write_session(&fixture.header, &fixture.rows, &fixture.result);
    assert_eq!(fixture.validate().unwrap(), fixture.result);
    let bad = super::synthetic(1084, false);
    let outcome = paired::assess(0, &bad).unwrap();
    assert_eq!(outcome["control_pass"], false);
    assert_eq!(outcome["invalid_controls"].as_array().unwrap().len(), 8);
    fixture.write_session(&fixture.header, &bad, &outcome);
    assert!(
        fixture
            .validate()
            .unwrap_err()
            .to_string()
            .contains("regression or invalid controls")
    );
}

#[test]
fn test_session_header_row_count_and_diagnostic_mutation_fail() {
    let fixture = Fixture::new();
    for (key, value) in [
        ("candidate_sha", json!("0".repeat(64))),
        ("protocol", json!("production-tokenizer-comparison-v1")),
        ("blocks_per_cell", json!(48)),
    ] {
        let mut header = fixture.header.clone();
        header[key] = value;
        fixture.write_session(&header, &fixture.rows, &fixture.result);
        assert!(fixture.validate().is_err());
    }
    for length in [fixture.rows.len() - 1, 48 * 24] {
        fixture.write_session(&fixture.header, &fixture.rows[..length], &fixture.result);
        assert!(
            fixture
                .validate()
                .unwrap_err()
                .to_string()
                .contains("incomplete tokenizer raw session")
        );
    }
    let mut altered = fixture.result.clone();
    altered["serial_diagnostics"]["same_pointer/forward/64/wall_ns"]["quarter_ratios"][0] =
        json!(0.123);
    fixture.write_session(&fixture.header, &fixture.rows, &altered);
    assert!(
        fixture
            .validate()
            .unwrap_err()
            .to_string()
            .contains("raw interval assessment mismatch")
    );
}

#[test]
fn test_output_receipt_identity_and_exact_timed_mode() {
    let fixture = Fixture::new();
    let receipt = fixture.output_receipt();
    fixture.write_outputs(&receipt);
    assert_eq!(
        validate_outputs(fixture.root(), &fixture.paths).unwrap(),
        fixture.addresses
    );
    for (key, value) in [("mode", json!("verify-only")), ("after", Value::Null)] {
        let mut bad = receipt.clone();
        bad[key] = value;
        fixture.write_outputs(&bad);
        assert!(validate_outputs(fixture.root(), &fixture.paths).is_err());
    }
    for (key, value) in [
        ("address", json!(2)),
        ("path", json!("wrong")),
        ("sha256", json!("0".repeat(64))),
        ("inode", json!(1)),
        ("outputs", json!({})),
    ] {
        let mut bad = receipt.clone();
        bad["before"][0][key] = value;
        bad["after"] = bad["before"].clone();
        fixture.write_outputs(&bad);
        assert!(validate_outputs(fixture.root(), &fixture.paths).is_err());
    }
}
