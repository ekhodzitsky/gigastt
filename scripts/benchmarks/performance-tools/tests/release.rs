//! Release authorization fixtures without GitHub calls.
use gigastt_performance_tools::release::{REQUIRED_JOBS, check_release};
use serde_json::{Value, json};

fn run() -> Value {
    json!({"id":10,"head_sha":"a".repeat(40),"event":"push","head_branch":"main",
        "status":"completed","conclusion":"success"})
}

fn jobs() -> Vec<Value> {
    REQUIRED_JOBS
        .into_iter()
        .map(|name| json!({"name":name,"conclusion":"success"}))
        .collect()
}

#[test]
fn test_exact_successful_main_ci_only() {
    let commit = "a".repeat(40);
    assert_eq!(check_release(&[run()], &jobs(), &commit).unwrap(), 10);
    for (key, value) in [
        ("head_sha", json!("b".repeat(40))),
        ("event", json!("pull_request")),
        ("head_branch", json!("branch")),
        ("status", json!("in_progress")),
        ("conclusion", json!("failure")),
        ("conclusion", json!("cancelled")),
    ] {
        let mut record = run();
        record[key] = value;
        assert!(check_release(&[record], &jobs(), &commit).is_err(), "{key}");
    }
}

#[test]
fn test_latest_failed_run_or_attempt_blocks_previous_success() {
    let commit = "a".repeat(40);
    let mut latest = run();
    latest["id"] = json!(11);
    latest["event"] = json!("workflow_dispatch");
    assert_eq!(
        check_release(&[latest.clone()], &jobs(), &commit).unwrap(),
        11
    );
    latest["conclusion"] = json!("failure");
    assert!(check_release(&[run(), latest], &jobs(), &commit).is_err());
    let mut latest_attempt = run();
    latest_attempt["run_attempt"] = json!(2);
    latest_attempt["conclusion"] = json!("failure");
    assert!(check_release(&[run(), latest_attempt], &jobs(), &commit).is_err());
}

#[test]
fn test_each_required_gate_must_succeed() {
    let commit = "a".repeat(40);
    assert!(check_release(&[], &jobs(), &commit).is_err());
    for index in 0..REQUIRED_JOBS.len() {
        let mut missing = jobs();
        missing.remove(index);
        assert!(check_release(&[run()], &missing, &commit).is_err());
        for value in [
            json!("failure"),
            json!("cancelled"),
            json!("skipped"),
            Value::Null,
        ] {
            let mut failed = jobs();
            failed[index]["conclusion"] = value;
            assert!(check_release(&[run()], &failed, &commit).is_err());
        }
    }
}
