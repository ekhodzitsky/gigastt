//! Only inherited roles or a valid CPU fingerprint mismatch may search older anchors.

use gigastt_identity_tools::{
    ProofError, Result, Role,
    commands::Context,
    receipt::Evidence,
    search::{SearchBackend, check, search_anchors},
};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, VecDeque},
    path::PathBuf,
};

struct Fixture {
    anchors: VecDeque<(String, String)>,
    runs: VecDeque<(Value, bool)>,
    receipts: VecDeque<Result<Value>>,
    software: Value,
    lookups: usize,
    loads: usize,
    observations: usize,
    mains: usize,
}

impl Fixture {
    fn new() -> Self {
        Self {
            anchors: VecDeque::from([
                ("b".repeat(40), "d".repeat(40)),
                ("e".repeat(40), "f".repeat(40)),
            ]),
            runs: VecDeque::from([
                (json!({"id":1,"run_attempt":1}), true),
                (json!({"id":2,"run_attempt":1}), true),
            ]),
            receipts: VecDeque::new(),
            software: json!({"cpu":"same"}),
            lookups: 0,
            loads: 0,
            observations: 0,
            mains: 0,
        }
    }

    fn value(&self, head: &str) -> Value {
        json!({"software":self.software,"head":head})
    }
}

impl SearchBackend for Fixture {
    fn next_anchor(&mut self) -> Result<Option<(String, String)>> {
        Ok(self.anchors.pop_front())
    }
    fn find_run(&mut self, _: &str) -> Result<(Value, bool)> {
        self.lookups += 1;
        Ok(self.runs.pop_front().unwrap())
    }
    fn load_receipt(&mut self, _: &Value) -> Result<Value> {
        self.loads += 1;
        self.receipts.pop_front().unwrap()
    }
    fn software_identity(&mut self) -> Result<Value> {
        self.observations += 1;
        Ok(self.software.clone())
    }
    fn expected_receipt(&mut self, evidence: &Evidence, software: &Value) -> Result<Value> {
        Ok(json!({"head":evidence.head,"software":software}))
    }
    fn verify_main(&mut self) -> Result<()> {
        self.mains += 1;
        Ok(())
    }
}

#[test]
fn test_force_physical_does_not_read_previous_receipt() {
    let context = Context {
        root: PathBuf::new(),
        environment: BTreeMap::new(),
        temp: PathBuf::new(),
    };
    assert_eq!(
        check(&context, Role::Bench, &"a".repeat(40), true).unwrap_err(),
        ProofError::Mismatch("explicit full or pilot run".to_owned())
    );
}

#[test]
fn test_bounded_search_never_loads_skipped_role_receipts() {
    let mut f = Fixture::new();
    f.runs[0].1 = false;
    f.receipts.push_back(Ok(f.value(&"e".repeat(40))));
    search_anchors(&mut f, Role::Bench).unwrap();
    assert_eq!((f.lookups, f.loads, f.observations, f.mains), (2, 1, 1, 1));
}

#[test]
fn test_mismatched_accepted_receipt_requires_physical() {
    let mut f = Fixture::new();
    f.anchors.pop_back();
    let mut value = f.value(&"b".repeat(40));
    value["software"]["cpu"] = json!("different");
    f.receipts.push_back(Ok(value));
    assert!(search_anchors(&mut f, Role::Bench).is_err());
}

#[test]
fn test_cpu_mismatch_may_find_older_exact_physical_role() {
    let mut f = Fixture::new();
    let mut old = f.value(&"b".repeat(40));
    old["software"]["cpu"] = json!("different");
    f.receipts.push_back(Ok(old));
    f.receipts.push_back(Ok(f.value(&"e".repeat(40))));
    search_anchors(&mut f, Role::Asr).unwrap();
    assert_eq!((f.loads, f.observations, f.mains), (2, 1, 1));
}

#[test]
fn test_non_cpu_input_mismatch_never_tries_older_role() {
    for (field, value) in [
        ("native_ort", json!("0".repeat(64))),
        ("models", json!({"speaker":"0".repeat(64)})),
        ("tools", json!([["0".repeat(64), "e".repeat(64)]])),
        ("packages", json!("0".repeat(64))),
        ("cpu", json!("malformed")),
    ] {
        let mut f = Fixture::new();
        f.software = json!({"cpu":"a".repeat(64),"native_ort":"b".repeat(64),"models":{"speaker":"c".repeat(64)},
            "tools":[["d".repeat(64),"e".repeat(64)]],"packages":"f".repeat(64)});
        let mut old = f.value(&"b".repeat(40));
        old["software"][field] = value;
        f.receipts.push_back(Ok(old));
        assert!(search_anchors(&mut f, Role::Speaker).is_err());
        assert_eq!(f.lookups, 1);
    }
}

#[test]
fn test_missing_or_expired_evidence_stops_search() {
    for reason in [
        "receipt unavailable",
        "receipt archive integrity or size differs",
    ] {
        let mut f = Fixture::new();
        f.receipts
            .push_back(Err(ProofError::Mismatch(reason.to_owned())));
        assert!(search_anchors(&mut f, Role::Asr).is_err());
        assert_eq!((f.lookups, f.observations), (1, 0));
    }
}

#[test]
fn test_uncertain_receipt_never_tries_older_role() {
    for old in [
        json!({"software":{"cpu":"same"},"head":"wrong"}),
        json!({"software":{"cpu":[]},"head":"b".repeat(40)}),
    ] {
        let mut f = Fixture::new();
        f.receipts.push_back(Ok(old));
        assert!(search_anchors(&mut f, Role::Bench).is_err());
        assert_eq!(f.lookups, 1);
    }
}
