//! Separate physical witnesses across a complete, verified benchmark matrix.
use super::{Role, Value, WORKFLOW, api, json, physical_jobs, run};

const SHARDS: [Role; 5] = [
    Role::Decode,
    Role::Mel,
    Role::Resample,
    Role::Transcript,
    Role::Tokenizer,
];
const FIRST_SHARD: usize = 4;
const RNNT: usize = FIRST_SHARD + SHARDS.len();
const E2E_RNNT: usize = RNNT + 1;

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
    for name in ["decode", "mel", "resample", "transcript", "tokenizer"] {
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
            jobs[index + FIRST_SHARD]["steps"][step]["conclusion"] = json!("skipped");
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
    for role in SHARDS.into_iter().chain([
        Role::Asr,
        Role::Rnnt,
        Role::E2eRnnt,
        Role::Speaker,
        Role::Bench,
    ]) {
        assert!(api::check_jobs(jobs, role).is_err(), "{role}");
    }
}

fn paired_asr() -> Vec<Value> {
    let mut jobs = sharded_jobs();
    let mut worker = jobs[2].clone();
    for step in [
        "Bind ASR evidence to this attempt",
        "Retain verified ASR head",
    ] {
        worker["steps"].as_array_mut().unwrap().push(json!({
            "name":step,"status":"completed","conclusion":"success"
        }));
    }
    jobs[2]["steps"] = json!([
        {"name":"Require both heads to succeed","status":"completed","conclusion":"success"},
        {"name":"Verify both ASR heads","status":"completed","conclusion":"success"}
    ]);
    for head in ["rnnt", "e2e_rnnt"] {
        worker["name"] = json!(format!("ASR comparison ({head})"));
        jobs.push(worker.clone());
    }
    jobs
}

#[test]
fn test_asr_workers_do_not_share_receipts_or_override_other_roles() {
    for (index, role) in [(RNNT, Role::Rnnt), (E2E_RNNT, Role::E2eRnnt)] {
        let mut jobs = paired_asr();
        assert!(!api::check_jobs(&sharded_jobs(), role).unwrap());
        assert!(api::check_jobs(&jobs, role).unwrap());
        for step in [1, 3, 4] {
            jobs[index]["steps"][step]["conclusion"] = json!("skipped");
        }
        for other in [Role::Rnnt, Role::E2eRnnt, Role::Speaker, Role::Decode] {
            assert_eq!(api::check_jobs(&jobs, other).unwrap(), role != other);
        }
        assert!(!api::check_jobs(&jobs, Role::Asr).unwrap());
        assert!(!api::check_jobs(&jobs, Role::Bench).unwrap());
    }
}

#[test]
fn test_asr_evidence_must_match_the_selected_head_and_revisions() {
    use gigastt_identity_tools::receipt::verify_asr_measurement;
    let base = "a".repeat(40);
    let candidate = "b".repeat(40);
    let report = json!({
        "protocol":2, "inputs_verified":true, "heads":{"rnnt":{}}, "selected_head":"rnnt",
        "revisions":{"base":base, "candidate":candidate}
    });
    let verify = |report: &Value| verify_asr_measurement(report, "rnnt", &base, &candidate);
    verify(&report).unwrap();
    assert!(verify_asr_measurement(&report, "e2e_rnnt", &base, &candidate).is_err());
    for (field, invalid) in [
        ("protocol", json!(1)),
        ("inputs_verified", json!(false)),
        ("selected_head", json!("e2e_rnnt")),
        ("heads", json!({"rnnt":{}, "e2e_rnnt":{}})),
        ("heads", json!({"e2e_rnnt":{}})),
        ("revisions", json!({"base":candidate,"candidate":base})),
    ] {
        let mut changed = report.clone();
        changed[field] = invalid;
        assert!(verify(&changed).is_err(), "{field}");
    }
}

#[test]
fn test_asr_gate_rejects_mixed_missing_and_duplicate_heads() {
    let mut jobs = paired_asr();
    jobs[2] = physical_jobs()[2].clone();
    rejected(&jobs);
    let mut jobs = paired_asr();
    jobs[2]["steps"]
        .as_array_mut()
        .unwrap()
        .push(physical_jobs()[2]["steps"][1].clone());
    rejected(&jobs);
    let mut jobs = paired_asr();
    jobs[E2E_RNNT] = jobs[RNNT].clone();
    rejected(&jobs);
    let mut jobs = paired_asr();
    jobs.push(jobs[E2E_RNNT].clone());
    rejected(&jobs);
    for index in [2, RNNT, E2E_RNNT] {
        let mut jobs = paired_asr();
        jobs[index]["conclusion"] = json!("failure");
        rejected(&jobs);
        jobs.remove(index);
        rejected(&jobs);
    }
}

#[test]
fn test_every_asr_step_must_unambiguously_support_the_outcome() {
    for index in [2, RNNT, E2E_RNNT] {
        for step in 0..paired_asr()[index]["steps"].as_array().unwrap().len() {
            for state in ["skipped", "failure"] {
                let mut jobs = paired_asr();
                jobs[index]["steps"][step]["conclusion"] = json!(state);
                rejected(&jobs);
            }
            let mut jobs = paired_asr();
            let removed = jobs[index]["steps"].as_array_mut().unwrap().remove(step);
            rejected(&jobs);
            jobs[index]["steps"]
                .as_array_mut()
                .unwrap()
                .extend([removed.clone(), removed]);
            rejected(&jobs);
        }
    }
}

#[test]
fn test_bad_step_or_partial_enrollment_invalidates_all_anchors() {
    for index in FIRST_SHARD..RNNT {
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
    for index in 0..sharded_jobs().len() {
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
    let mut extra = jobs[FIRST_SHARD].clone();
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
    let mut jobs = paired_asr();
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
        for index in 0..jobs.len() {
            let mut mixed = jobs.clone();
            mixed[index][field] = value.clone();
            assert!(find(&mixed).is_err(), "{field}");
        }
    }
}
