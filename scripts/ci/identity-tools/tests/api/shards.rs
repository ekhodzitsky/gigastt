//! Separate physical witnesses across a complete, verified benchmark matrix.
use super::{Role, Value, WORKFLOW, api, json, physical_jobs, run};

const SHARDS: [Role; 4] = [Role::Decode, Role::Mel, Role::Resample, Role::Tokenizer];

fn sharded_jobs() -> Vec<Value> {
    let mut jobs = physical_jobs();
    let mut shard = jobs[0].clone();
    shard["steps"].as_array_mut().unwrap().push(json!({
        "name":"Retain verified benchmark shard","status":"completed","conclusion":"success"
    }));
    jobs[0]["steps"] = json!([
        {"name":"Require every comparison to succeed","status":"completed","conclusion":"success"},
        {"name":"Verify all benchmark shards","status":"completed","conclusion":"success"}
    ]);
    for name in ["decode", "mel", "resample", "tokenizer"] {
        shard["name"] = json!(format!("Benchmark comparison ({name})"));
        jobs.push(shard.clone());
    }
    jobs
}

#[test]
fn test_each_shard_can_only_reuse_its_own_physical_measurement() {
    for (index, role) in SHARDS.into_iter().enumerate() {
        let mut jobs = sharded_jobs();
        assert!(!api::check_jobs(&physical_jobs(), role).unwrap());
        assert!(api::check_jobs(&jobs, role).unwrap());
        for step in [0, 1, 3, 4] {
            jobs[index + 4]["steps"][step]["conclusion"] = json!("skipped");
        }
        for other in SHARDS {
            assert_eq!(api::check_jobs(&jobs, other).unwrap(), other != role);
        }
        assert!(!api::check_jobs(&jobs, Role::Bench).unwrap());
        assert!(api::check_jobs(&jobs, Role::Asr).unwrap());
        assert!(api::check_jobs(&jobs, Role::Speaker).unwrap());
    }
}

fn rejected(jobs: &[Value]) {
    for role in SHARDS
        .into_iter()
        .chain([Role::Asr, Role::Speaker, Role::Bench])
    {
        assert!(api::check_jobs(jobs, role).is_err(), "{role}");
    }
}

#[test]
fn test_bad_step_or_partial_enrollment_invalidates_all_anchors() {
    for index in 4..8 {
        for step in 0..6 {
            for state in ["failure", "skipped"] {
                let mut jobs = sharded_jobs();
                jobs[index]["steps"][step]["conclusion"] = json!(state);
                rejected(&jobs);
            }
            let mut jobs = sharded_jobs();
            let steps = jobs[index]["steps"].as_array_mut().unwrap();
            let removed = steps.remove(step);
            rejected(&jobs);
            let steps = jobs[index]["steps"].as_array_mut().unwrap();
            steps.extend([removed.clone(), removed]);
            rejected(&jobs);
        }
        let mut jobs = sharded_jobs();
        jobs[index]["steps"].as_array_mut().unwrap().truncate(2);
        rejected(&jobs);
    }
}

#[test]
fn test_aggregate_and_every_shard_must_succeed() {
    for index in 0..8 {
        let mut jobs = sharded_jobs();
        jobs[index]["conclusion"] = json!("failure");
        rejected(&jobs);
        let mut jobs = sharded_jobs();
        jobs.remove(index);
        rejected(&jobs);
    }
    let mut jobs = sharded_jobs();
    jobs[0] = physical_jobs()[0].clone();
    rejected(&jobs);
    let mut jobs = sharded_jobs();
    let mut extra = jobs[4].clone();
    extra["name"] = json!("Benchmark comparison (pilot)");
    jobs.push(extra);
    rejected(&jobs);
}

fn find(jobs: &[Value]) -> gigastt_identity_tools::Result<(Value, bool)> {
    let mut responses = [
        json!({"path":WORKFLOW,"state":"active","id":9}),
        json!({"total_count":1,"workflow_runs":[{"id":7,"created_at":"2026-01-02T00:00:00Z"}]}),
        run(),
        json!({"total_count":jobs.len(),"jobs":jobs}),
    ]
    .into_iter();
    api::find_run_with("owner/repo", &"a".repeat(40), Role::Speaker, |_| {
        Ok(responses.next().unwrap())
    })
}

#[test]
fn test_mixed_run_attempt_or_commit_is_rejected_for_unrelated_roles() {
    let mut jobs = sharded_jobs();
    for job in &mut jobs {
        job["run_id"] = json!(7);
        job["run_attempt"] = json!(1);
        job["head_sha"] = json!("a".repeat(40));
    }
    assert!(find(&jobs).unwrap().1);
    for (field, value) in [
        ("run_id", json!(8)),
        ("run_attempt", json!(2)),
        ("head_sha", json!("b".repeat(40))),
    ] {
        let mut mixed = jobs.clone();
        mixed[7][field] = value;
        assert!(find(&mixed).is_err(), "{field}");
    }
}
