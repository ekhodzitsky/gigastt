use super::*;
use crate::server::file_input::ExportParams;
use bytes::Bytes;

fn completed_job(text: String) -> Job {
    let mut job = Job::queued(Bytes::new(), ExportParams::default());
    job.status = JobStatus::Done;
    job.result = Some(gigastt_core::inference::TranscribeResult {
        text,
        words: vec![],
        duration_s: 1.0,
        confidence: None,
    });
    job
}

#[tokio::test]
async fn test_result_read_does_not_force_a_copy_on_cancel_or_terminal_subscription() {
    use crate::server::jobs::{JobEvent, job_event_channel};
    let store = InMemoryJobStore::new(RuntimeLimits::default());
    let job = completed_job("done".into());
    let id = store.create(job).await.unwrap();
    store.backdate(&id, 7200.0).await;
    let held = store.jobs.lock()[&id].job.clone();
    let cancel = store.transition(&id, JobTransition::Cancel).await.unwrap();
    assert_eq!(cancel, TransitionOutcome::Rejected(JobStatus::Done));
    let (tx, mut rx) = job_event_channel();
    assert!(store.subscribe(&id, tx).await.unwrap());
    assert!(matches!(rx.try_recv(), Ok(JobEvent::Done)));
    assert!(Arc::ptr_eq(&held, &store.jobs.lock()[&id].job));
    assert!(!store.is_full().await);
    assert!(store.get(&id).await.unwrap().is_none());
    assert_eq!(Arc::unwrap_or_clone(held).result.unwrap().text, "done");
}

#[test]
#[ignore = "synthetic lock-hold benchmark; run explicitly with --nocapture"]
fn benchmark_completed_status_lock_hold() {
    let store = InMemoryJobStore::new(RuntimeLimits::default());
    let job = completed_job("x".repeat(8 * 1024 * 1024));
    let id = job.id.clone();
    store.jobs.lock().insert(id.clone(), JobEntry::legacy(job));
    for legacy in [true, false] {
        let mut elapsed = std::time::Duration::ZERO;
        for _ in 0..200 {
            let jobs = store.jobs.lock();
            let started = std::time::Instant::now();
            let job = &jobs.get(&id).unwrap().job;
            if legacy {
                let snapshot = std::hint::black_box(job.as_ref().clone());
                elapsed += started.elapsed();
                drop(jobs);
                drop(snapshot);
            } else {
                let snapshot = std::hint::black_box(job.clone());
                elapsed += started.elapsed();
                drop(jobs);
                drop(snapshot);
            }
        }
        eprintln!(
            "legacy={legacy} mean_lock_hold_ns={}",
            elapsed.as_nanos() / 200
        );
    }
}
