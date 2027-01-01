//! Compare every concurrent result to the single-threaded output.
use super::*;
use crate::runtime::coreml::bridge;
use crate::runtime::coreml::encoder_session::pad_time;
use std::sync::{Arc, Barrier};

const THREADS: usize = 4;
const PER_THREAD: usize = 5;
const N: usize = 768;
type Output = (Vec<f32>, Vec<usize>);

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
    let weak = Arc::downgrade(&model);
    let cases = reference_cases(&model)?;
    run_workers(model, cases)?;
    assert!(weak.upgrade().is_none());
    Ok(())
}

type Case = (Vec<f32>, Output);

fn reference_cases(model: &bridge::SharedModel) -> anyhow::Result<Vec<Case>> {
    let mut cases = Vec::new();
    for seed in 0..THREADS {
        let mel = input(seed);
        let reference = bridge::predict_f32(model, &mel, &[1, N_MELS, N])?;
        assert_eq!(reference.1, [1, 768, N / 4]);
        assert_eq!(reference.0.len(), 768 * (N / 4));
        cases.push((mel, reference));
    }
    assert!(cases.windows(2).all(|pair| pair[0].1 != pair[1].1));
    Ok(cases)
}

fn run_workers(model: Arc<bridge::SharedModel>, cases: Vec<Case>) -> anyhow::Result<()> {
    let start = Barrier::new(THREADS + 1);
    std::thread::scope(|scope| -> anyhow::Result<()> {
        let mut workers = Vec::new();
        for id in 0..THREADS {
            let (start, model, cases) = (&start, Arc::clone(&model), &cases);
            workers.push(scope.spawn(move || -> anyhow::Result<()> {
                start.wait();
                for round in 0..PER_THREAD {
                    let (mel, reference) = &cases[(id + round) % THREADS];
                    let output = bridge::predict_f32(&model, mel, &[1, N_MELS, N])?;
                    check(&output, reference);
                }
                Ok(())
            }));
        }
        drop(model);
        start.wait();
        for worker in workers {
            worker
                .join()
                .map_err(|_| anyhow::anyhow!("prediction worker panicked"))??;
        }
        Ok(())
    })
}
