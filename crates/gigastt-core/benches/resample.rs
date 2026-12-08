//! Criterion micro-benchmark for the rubato polyphase resampler.
//!
//! Synthetic input only (sine + noise) — no model required. Run with
//! `cargo bench -p gigastt-core --features __internals`.

use criterion::{criterion_group, criterion_main};

#[path = "support/resample_workload.rs"]
mod resample_workload;

criterion_group!(benches, resample_workload::bench_resample);
criterion_main!(benches);
