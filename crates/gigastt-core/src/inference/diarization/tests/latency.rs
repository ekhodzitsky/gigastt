//! Paired WeSpeaker latency measurements and diagnostic controls.
use super::*;

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

pub(super) struct Timings {
    candidate: Vec<f64>,
    reference: Vec<f64>,
    ratio: f64,
}

pub(super) fn time_pairs(
    encoder: &impl Embedder,
    oracle: &CpuOracle,
    clips: &[Vec<f32>],
) -> Timings {
    let mut ratios = Vec::new();
    let mut candidate = Vec::new();
    let mut reference = Vec::new();
    for round in 0..7 {
        let mut times = [0.0; 2];
        // Alternate order to avoid consistently favoring the warmed CPU.
        for which in [round % 2, 1 - round % 2] {
            let start = Instant::now();
            for clip in clips {
                let result = if which == 0 {
                    encoder.embed(clip)
                } else {
                    oracle.embed(clip)
                };
                std::hint::black_box(result.unwrap());
            }
            times[which] = start.elapsed().as_secs_f64();
        }
        candidate.push(times[0]);
        reference.push(times[1]);
        ratios.push(times[0] / times[1]);
    }
    Timings {
        candidate,
        reference,
        ratio: median(&mut ratios),
    }
}

pub(super) fn legacy_encoder(model: &Path) -> FbankOnnxExtractor {
    FbankOnnxExtractor::new(
        model,
        SPEAKER_EMBEDDING_DIM,
        SPEAKER_POOL_SIZE,
        polyvoice::onnx::ExecutionProvider::Cpu,
    )
    .unwrap()
}

pub(super) fn controls(model: &Path, oracle: &CpuOracle, clips: &[Vec<f32>]) {
    // Retain a measured control for the backend this repair replaced. Its
    // timing is diagnostic; only the production/oracle ratio gates CI.
    let legacy = legacy_encoder(model);
    let times = time_pairs(&legacy, oracle, clips);
    eprintln!(
        "legacy tract control {}",
        serde_json::json!({
            "legacy_seconds": median(&mut times.candidate.clone()),
            "oracle_seconds": median(&mut times.reference.clone()),
            "ratio": times.ratio, "legacy_round_seconds": times.candidate,
            "oracle_round_seconds": times.reference,
        })
    );
    let threaded = CpuOracle::new(model, 1);
    let mut threaded_times = Vec::new();
    for _ in 0..7 {
        let started = Instant::now();
        for clip in clips {
            std::hint::black_box(threaded.embed(clip).unwrap());
        }
        threaded_times.push(started.elapsed().as_secs_f64());
    }
    eprintln!(
        "single-thread CPU control {}",
        serde_json::json!({"intra_threads": 1, "seconds": median(&mut threaded_times)})
    );
}

pub(super) fn check_latency(
    times: Timings,
    clips: usize,
    load_seconds: f64,
    reference_threads: usize,
) {
    let Timings {
        candidate,
        reference,
        ratio,
    } = times;
    let rounds = candidate.len();
    eprintln!(
        "speaker performance {}",
        serde_json::json!({
            "load_seconds": load_seconds,
            "candidate_seconds": median(&mut candidate.clone()),
            "oracle_seconds": median(&mut reference.clone()),
            "ratio": ratio,
            "clips": clips,
            "intra_threads": reference_threads,
            "onnx_runtime": ort::info(),
            "rounds": rounds,
            "candidate_round_seconds": candidate,
            "oracle_round_seconds": reference,
        })
    );
    // Broad enough for hosted-runner noise, tight enough to catch a backend swap.
    assert!(
        ratio <= 1.2,
        "speaker inference is {ratio:.2}x slower than the CPU oracle (limit 1.2x)"
    );
}
