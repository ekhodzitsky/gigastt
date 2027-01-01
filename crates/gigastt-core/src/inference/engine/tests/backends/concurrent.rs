//! Compare every concurrent result to the single-threaded output.
use super::*;
use crate::runtime::coreml::bridge;
use crate::runtime::coreml::encoder_session::pad_time;
use std::sync::Arc;

const THREADS: usize = 4;
const PER_THREAD: usize = 5;
const N: usize = 768;

fn input(seed: usize) -> Vec<f32> {
    // Deterministic-but-non-trivial mel input padded to the 768 window.
    const T: usize = 600;
    let mut mel = vec![0.0f32; N_MELS * T];
    for (i, v) in mel.iter_mut().enumerate() {
        *v = (((i + seed) % 97) as f32 * 0.013 - 0.5).sin();
    }
    pad_time(&mel, N_MELS, T, N)
}

fn check((out, shape): &Output, (reference, expected): &Output) {
    assert_eq!(shape, expected);
    assert_eq!(out.len(), reference.len());
    assert!(out.iter().all(|v| v.is_finite()));
    assert!(
        out.iter()
            .zip(reference)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
}

pub(super) fn deterministic() -> anyhow::Result<()> {
    let pkg = Path::new(&crate::model::default_model_dir())
        .join("ane")
        .join(crate::model::ane_package_dir_name(N));
    anyhow::ensure!(crate::model::ane_package_complete(&pkg), "missing {pkg:?}");
    let model = Arc::new(bridge::compile_and_load(&pkg, true)?);
    let padded = Arc::new(input(0));
    // Single-threaded reference output.
    let reference =
        bridge::predict_f32(&model, &padded, &[1, N_MELS, N]).expect("reference predict");

    let mut handles = Vec::with_capacity(THREADS);
    for _ in 0..THREADS {
        let model = Arc::clone(&model);
        let padded = Arc::clone(&padded);
        handles.push(std::thread::spawn(move || {
            let mut outs = Vec::with_capacity(PER_THREAD);
            for _ in 0..PER_THREAD {
                let (out, shape) = bridge::predict_f32(&model, &padded, &[1, N_MELS, N])
                    .expect("concurrent predict");
                outs.push((out, shape));
            }
            outs
        }));
    }

    let mut total = 0usize;
    for h in handles {
        let outs = h.join().expect("thread did not panic");
        for out in outs {
            check(&out, &reference);
            total += 1;
        }
    }
    eprintln!(
        "concurrent OK: {THREADS} threads x {PER_THREAD} predicts = {total} runs, all deterministic & finite"
    );
    Ok(())
}
