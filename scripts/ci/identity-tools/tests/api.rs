//! Fail-closed GitHub workflow, job, receipt and bounded API controls.

use gigastt_identity_tools::{
    MAX_RECEIPT, Role, WORKFLOW,
    api::{self, PHYSICAL_STEPS},
    commands::{digest, search_timeout},
};
use serde_json::{Value, json};
use std::{
    io::{Cursor, Write},
    time::{Duration, Instant},
};
use zip::{ZipWriter, write::SimpleFileOptions};

#[path = "api/shards.rs"]
mod shards;

fn run() -> Value {
    json!({"id":7, "workflow_id":9, "path":WORKFLOW, "event":"workflow_dispatch",
        "status":"completed", "conclusion":"success", "run_attempt":1, "head_sha":"a".repeat(40),
        "repository":{"full_name":"owner/repo"}, "head_repository":{"full_name":"owner/repo"}})
}

fn physical_jobs() -> Vec<Value> {
    PHYSICAL_STEPS
        .iter()
        .enumerate()
        .map(|(index, (name, steps))| {
            let mut enrolled = steps.to_vec();
            if index != 3 {
                enrolled.extend([
                    "Check accepted physical performance identity",
                    "Record physical performance identity",
                    "Upload physical performance identity",
                ]);
            }
            let rows: Vec<_> = enrolled
                .iter()
                .map(|step| json!({"name":step,"status":"completed","conclusion":"success"}))
                .collect();
            json!({"name":name,"status":"completed","conclusion":"success","steps":rows})
        })
        .collect()
}

#[test]
fn test_run_identity() {
    let current = run();
    api::check_run(&current, "owner/repo", 9, &"a".repeat(40)).unwrap();
    for (key, value) in [
        ("head_sha", json!("b".repeat(40))),
        ("workflow_id", json!(8)),
        ("event", json!("push")),
        ("conclusion", json!("failure")),
        ("run_attempt", json!(0)),
        ("run_attempt", json!(true)),
        ("head_repository", json!({"full_name":"fork/repo"})),
    ] {
        let mut changed = current.clone();
        changed[key] = value;
        assert!(
            api::check_run(&changed, "owner/repo", 9, &"a".repeat(40)).is_err(),
            "{key}"
        );
    }
}

#[test]
fn test_physical_jobs_not_inherited() {
    let mut jobs = physical_jobs();
    for role in [Role::Bench, Role::Speaker, Role::Asr] {
        assert!(api::check_jobs(&jobs, role).unwrap());
    }
    let steps = jobs[0]["steps"].as_array_mut().unwrap();
    for step in steps {
        if step["name"] != "Check accepted physical performance identity" {
            step["conclusion"] = json!("skipped");
        }
    }
    assert!(!api::check_jobs(&jobs, Role::Bench).unwrap());
    assert!(api::check_jobs(&jobs, Role::Speaker).unwrap());
    assert!(api::check_jobs(&jobs, Role::Asr).unwrap());
    jobs[0]["steps"][0]["conclusion"] = json!("success");
    assert!(api::check_jobs(&jobs, Role::Speaker).is_err());
}

#[test]
fn test_failed_or_duplicate_step_requires_full() {
    for index in 0..4 {
        let mut jobs = physical_jobs();
        jobs[index]["steps"][0]["conclusion"] = json!("failure");
        assert!(api::check_jobs(&jobs, Role::Bench).is_err());
        jobs[index]["steps"][0]["conclusion"] = json!("success");
        let duplicate = jobs[index]["steps"][0].clone();
        jobs[index]["steps"].as_array_mut().unwrap().push(duplicate);
        assert!(api::check_jobs(&jobs, Role::Bench).is_err());
    }
}

#[test]
fn test_latest_failed_or_ambiguous_run_never_falls_back() {
    let workflow = json!({"path":WORKFLOW,"state":"active","id":9});
    let rows = json!([{"id":1,"created_at":"2026-01-01T00:00:00Z"},{"id":2,"created_at":"2026-01-02T00:00:00Z"}]);
    let mut failed = run();
    failed["id"] = json!(2);
    failed["conclusion"] = json!("failure");
    let mut responses = vec![
        workflow.clone(),
        json!({"total_count":2,"workflow_runs":rows}),
        failed,
    ]
    .into_iter();
    let result = api::find_run_with("owner/repo", &"a".repeat(40), Role::Bench, |_| {
        Ok(responses.next().unwrap())
    });
    assert!(result.is_err());
    assert!(responses.next().is_none());
    let rows = json!([{"id":1,"created_at":"same"},{"id":2,"created_at":"same"}]);
    let mut responses = vec![workflow, json!({"total_count":2,"workflow_runs":rows})].into_iter();
    let result = api::find_run_with("owner/repo", &"a".repeat(40), Role::Bench, |_| {
        Ok(responses.next().unwrap())
    });
    assert!(result.is_err());
    assert!(responses.next().is_none());
}

fn archive() -> Vec<u8> {
    let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
    zip.start_file("bench.json", SimpleFileOptions::default())
        .unwrap();
    zip.write_all(br#"{"schema":1}"#).unwrap();
    zip.finish().unwrap().into_inner()
}

#[test]
fn test_artifact_digest_identity_and_member_bound() {
    let data = archive();
    let row = json!({"id":6,"name":"performance-identity-bench-1","expired":false,
        "size_in_bytes":data.len(),"digest":format!("sha256:{}",digest(&data))});
    let inventory = json!({"total_count":1,"artifacts":[row]});
    let selected = api::select_artifact(&inventory, Role::Bench, 1).unwrap();
    assert_eq!(
        api::decode_archive(&data, selected, Role::Bench).unwrap(),
        json!({"schema":1})
    );
    let mut corrupt = selected.clone();
    corrupt["digest"] = json!(format!("sha256:{}", "0".repeat(64)));
    assert!(api::decode_archive(&data, &corrupt, Role::Bench).is_err());
    for (key, value) in [
        ("expired", json!(true)),
        ("name", json!("performance-identity-bench-2")),
        ("size_in_bytes", json!(MAX_RECEIPT)),
    ] {
        let mut row = selected.clone();
        row[key] = value;
        assert!(
            api::select_artifact(&json!({"total_count":1,"artifacts":[row]}), Role::Bench, 1)
                .is_err()
        );
    }
}

#[test]
fn test_search_api_timeout_bounded() {
    let now = Instant::now();
    assert_eq!(
        search_timeout(Some(now + Duration::from_secs(100))).unwrap(),
        Duration::from_secs(45)
    );
    let near = search_timeout(Some(now + Duration::from_secs(1))).unwrap();
    assert!(near <= Duration::from_secs(1) && !near.is_zero());
    assert!(search_timeout(Some(now)).is_err());
}

#[test]
fn test_unrelated_malformed_job_or_artifact_inventory_fails_closed() {
    let mut jobs = physical_jobs();
    jobs.push(json!({"status":"completed"}));
    assert!(api::check_jobs(&jobs, Role::Bench).is_err());
    let data = archive();
    let row = json!({
        "id":6,"name":"performance-identity-bench-1","expired":false,"size_in_bytes":data.len(),
        "digest":format!("sha256:{}",digest(&data))
    });
    let invalid = json!({"total_count":2,"artifacts":[row,{"id":7}]});
    assert!(api::select_artifact(&invalid, Role::Bench, 1).is_err());
}

#[test]
fn test_distributed_measurement_cannot_claim_one_machine_identity() {
    let mut jobs = physical_jobs();
    let comparison = jobs[0].clone();
    jobs[0]["steps"] = json!([
        {"name":"Require every comparison to succeed","status":"completed","conclusion":"success"},
        {"name":"Verify all benchmark shards","status":"completed","conclusion":"success"}
    ]);
    for shard in ["decode", "mel", "resample", "transcript", "tokenizer"] {
        let mut job = comparison.clone();
        job["name"] = json!(format!("Benchmark comparison ({shard})"));
        job["steps"].as_array_mut().unwrap().truncate(2);
        jobs.push(job);
    }
    assert!(api::check_jobs(&jobs, Role::Speaker).unwrap());
    assert!(!api::check_jobs(&jobs, Role::Bench).unwrap());
    jobs[4]["steps"][1]["conclusion"] = json!("skipped");
    assert!(api::check_jobs(&jobs, Role::Speaker).is_err());
    jobs.pop();
    assert!(api::check_jobs(&jobs, Role::Asr).is_err());
}
