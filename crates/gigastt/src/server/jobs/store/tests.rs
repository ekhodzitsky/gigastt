use super::*;
use crate::server::file_input::ExportParams;
use bytes::Bytes;

#[test]
#[ignore = "synthetic lock-hold benchmark; run explicitly with --nocapture"]
fn benchmark_completed_status_lock_hold() {
    let store = InMemoryJobStore::new(RuntimeLimits::default());
    let mut job = Job::queued(Bytes::new(), ExportParams::default());
    job.status = JobStatus::Done;
    job.result = Some(gigastt_core::inference::TranscribeResult {
        text: "x".repeat(8 * 1024 * 1024),
        words: vec![],
        duration_s: 1.0,
        confidence: None,
    });
    let id = job.id.clone();
    store.jobs.lock().insert(id.clone(), JobEntry::legacy(job));
    for legacy in [true, false] {
        let mut elapsed = std::time::Duration::ZERO;
        for _ in 0..200 {
            let jobs = store.jobs.lock();
            let started = std::time::Instant::now();
            let job = &jobs.get(&id).unwrap().job;
            if legacy {
                let snapshot = std::hint::black_box(job.clone());
                elapsed += started.elapsed();
                drop(jobs);
                drop(snapshot);
            } else {
                let snapshot =
                    std::hint::black_box((job_status_metadata(job), job.partial.clone()));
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
