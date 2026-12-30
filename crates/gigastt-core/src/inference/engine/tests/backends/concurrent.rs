//! Compare every concurrent result to the single-threaded output.
use super::*;
use crate::runtime::coreml::bridge;
use crate::runtime::coreml::encoder_session::{SharedModel, pad_time};
use std::sync::Arc;

const THREADS: usize = 4;
const PER_THREAD: usize = 5;
const N: usize = 768;
type Output = (Vec<f32>, Vec<usize>);

fn load_model() -> Option<Arc<SharedModel>> {
    let model_dir = crate::model::default_model_dir();
    let pkg = Path::new(&model_dir)
        .join("ane")
        .join(crate::model::ane_package_dir_name(768));
    if !crate::model::ane_package_complete(&pkg) {
        eprintln!("SKIP: ANE bucket-768 package missing at {}", pkg.display());
        return None;
    }

    // Compile + load ONCE; share across threads (the production sharing model).
    Some(Arc::new(SharedModel(
        bridge::compile_and_load(&pkg, true).expect("compile_and_load bucket-768"),
    )))
}

fn input() -> Arc<Vec<f32>> {
    // Deterministic-but-non-trivial mel input padded to the 768 window.
    const T: usize = 600;
    let mut mel = vec![0.0f32; N_MELS * T];
    for (i, v) in mel.iter_mut().enumerate() {
        *v = ((i % 97) as f32 * 0.013 - 0.5).sin();
    }
    Arc::new(pad_time(&mel, N_MELS, T, N))
}

fn check((out, shape): &Output, (reference, ref_shape): &Output) {
    assert_eq!(shape, ref_shape, "concurrent output shape diverged");
    assert_eq!(
        out.len(),
        reference.len(),
        "concurrent output length diverged"
    );
    assert!(
        out.iter().all(|v| v.is_finite()),
        "concurrent output has non-finite values"
    );
    // Bit-for-bit determinism: same model + same input -> same output.
    assert_eq!(
        out, reference,
        "concurrent prediction diverged from the single-threaded reference"
    );
}

pub(super) fn deterministic() {
    let Some(model) = load_model() else {
        return;
    };
    let padded = input();
    // Single-threaded reference output.
    let reference = bridge::predict_f32(&model.0, "mel", &padded, &[1, N_MELS, N], "encoded")
        .expect("reference predict");

    let mut handles = Vec::with_capacity(THREADS);
    for _ in 0..THREADS {
        let model = Arc::clone(&model);
        let padded = Arc::clone(&padded);
        handles.push(std::thread::spawn(move || {
            let mut outs = Vec::with_capacity(PER_THREAD);
            for _ in 0..PER_THREAD {
                let (out, shape) =
                    bridge::predict_f32(&model.0, "mel", &padded, &[1, N_MELS, N], "encoded")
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
}
