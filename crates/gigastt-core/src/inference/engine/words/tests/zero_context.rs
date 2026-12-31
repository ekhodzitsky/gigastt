use super::*;
use std::cell::{Cell, RefCell};

fn check_frame(frame_index: usize, limit: Option<usize>) -> anyhow::Result<()> {
    super::infer::check_token_frame_limit(
        &[decode::TokenInfo {
            token_id: 0,
            frame_index,
            confidence: 1.0,
        }],
        limit,
    )
}

#[test]
fn test_file_zero_context_defers_fallback_until_first_synthetic_token() {
    let physical = vec![-0.25f32; crate::inference::windows::CHUNK_WINDOW_SAMPLES_ORT];
    for index in [599, 600, 649] {
        let calls = RefCell::new(Vec::new());
        let result = decode_file_zero_context(&physical, true, None, |samples, limit| {
            calls.borrow_mut().push((samples.len(), limit));
            assert!(
                samples[..physical.len()]
                    .iter()
                    .all(|x| x.to_bits() == (-0.25f32).to_bits())
            );
            if let Some(limit) = limit {
                assert!(samples[physical.len()..].iter().all(|x| x.to_bits() == 0));
                check_frame(index, Some(limit))?;
                Ok("candidate")
            } else {
                Ok("original")
            }
        })
        .unwrap();
        if index == 599 {
            assert_eq!(result, "candidate");
            assert_eq!(*calls.borrow(), [(416_000, Some(600))]);
        } else {
            assert_eq!(result, "original");
            assert_eq!(*calls.borrow(), [(416_000, Some(600)), (384_000, None)]);
        }
    }
}

#[test]
fn test_file_zero_context_does_not_retry_real_inference_error() {
    let physical = vec![0.; 384_000];
    let calls = Cell::new(0);
    let result = decode_file_zero_context(&physical, true, None, |_, _| {
        calls.set(calls.get() + 1);
        Err::<(), _>(anyhow::anyhow!("model error"))
    });
    assert!(matches!(result, Err(GigasttError::Inference { .. })));
    assert_eq!(calls.get(), 1);
}

#[test]
fn test_file_zero_context_abort_prevents_native_fallback() {
    let physical = vec![0.; 384_000];
    let calls = Cell::new(0);
    let cancelled = std::sync::atomic::AtomicBool::new(false);
    let abort = || cancelled.load(std::sync::atomic::Ordering::Relaxed);
    let result = decode_file_zero_context(&physical, true, Some(&abort), |_, limit| {
        calls.set(calls.get() + 1);
        cancelled.store(true, std::sync::atomic::Ordering::Relaxed);
        check_frame(600, limit)
    });
    assert!(matches!(result, Err(GigasttError::Cancelled)));
    assert_eq!(calls.get(), 1);
}

#[test]
fn test_file_zero_context_default_and_nonfull_windows_passthrough() {
    for (enabled, len) in [(false, 384_000), (true, 383_999), (true, 384_001)] {
        let physical = vec![0.; len];
        let calls = Cell::new(0);
        decode_file_zero_context(&physical, enabled, None, |samples, limit| {
            calls.set(calls.get() + 1);
            assert!(std::ptr::eq(samples.as_ptr(), physical.as_ptr()));
            assert_eq!(samples.len(), len);
            assert_eq!(limit, None);
            Ok(())
        })
        .unwrap();
        assert_eq!(calls.get(), 1);
    }
}

#[test]
fn test_file_zero_context_cancelled_candidate_or_fallback_is_not_returned() {
    let physical = vec![0.; 384_000];
    for cancel_on_call in [1, 2] {
        let calls = Cell::new(0);
        let cancelled = std::sync::atomic::AtomicBool::new(false);
        let abort = || cancelled.load(std::sync::atomic::Ordering::Relaxed);
        let result = decode_file_zero_context(&physical, true, Some(&abort), |_, limit| {
            let call = calls.get() + 1;
            calls.set(call);
            if call == cancel_on_call {
                // Successful decode returned its prefix, but the caller
                // cancelled before it could be published.
                cancelled.store(true, std::sync::atomic::Ordering::Relaxed);
                return Ok("current window");
            }
            check_frame(600, limit)?;
            Ok("current window")
        });
        assert!(matches!(result, Err(GigasttError::Cancelled)));
        assert_eq!(calls.get(), cancel_on_call);
    }
}

#[cfg(feature = "file-decode")]
#[test]
fn test_file_zero_context_native_window_fallback_and_cancel_preserve_publication() {
    for cancel_on in [None, Some(2), Some(3)] {
        native::run(cancel_on);
    }
}
#[cfg(feature = "file-decode")]
mod native {
    use super::*;
    use crate::runtime::{
        RuntimeError, RuntimeSession,
        tensor::{Shape, Tensor, TensorData},
    };
    use std::{
        collections::HashSet,
        sync::{
            Arc, Mutex,
            atomic::{AtomicBool, AtomicU64, Ordering},
        },
    };

    const ENC_DIM: usize = 768;
    // Sentinels in channel zero identify exact frames. One nonblank per
    // sentinel, then blank, drives the real greedy loop without weights.
    struct Encoder {
        calls: Arc<Mutex<Vec<i64>>>,
        cancel_on: Option<usize>,
    }
    impl RuntimeSession for Encoder {
        fn run(&self, input: &[Tensor]) -> Result<Vec<Tensor>, RuntimeError> {
            let mut calls = self.calls.lock().unwrap();
            calls.push(input[1].view().data().as_i64().unwrap()[0]);
            let call = calls.len();
            let len = if call == 3 { 600 } else { 650 };
            let mut encoded = vec![0.; ENC_DIM * len];
            encoded[if call == 1 {
                50
            } else if call == 2 {
                200
            } else {
                100
            }] = (call * 10) as f32;
            // Unless this is the successful-but-cancelled padded decode,
            // emit a synthetic label. It must invalidate the whole window.
            if call == 2 && self.cancel_on != Some(2) {
                encoded[600] = (call * 10 + 1) as f32;
            }
            if self.cancel_on == Some(call) {
                encoded[len - 1] = -1.;
            }
            Ok(vec![
                Tensor::new(Shape::new(vec![1, ENC_DIM, len]), TensorData::F32(encoded)).unwrap(),
                Tensor::new(Shape::new(vec![1]), TensorData::I64(vec![len as i64])).unwrap(),
            ])
        }
    }
    struct Joiner {
        emitted: Mutex<HashSet<u32>>,
        abort: Arc<AtomicBool>,
    }
    impl RuntimeSession for Joiner {
        fn run(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>, RuntimeError> {
            let sentinel = inputs[0].view().data().as_f32().unwrap()[0];
            if sentinel < 0. {
                self.abort.store(true, Ordering::Relaxed);
            }
            let emit = sentinel > 0. && self.emitted.lock().unwrap().insert(sentinel.to_bits());
            Ok(vec![
                Tensor::new(
                    Shape::new(vec![1, 1, 2]),
                    TensorData::F32(if emit { vec![10., 0.] } else { vec![0., 10.] }),
                )
                .unwrap(),
            ])
        }
    }

    fn audio() -> bytes::Bytes {
        bytes::Bytes::from(crate::test_support::pcm16_wav(
            &vec![0; 46 * 16_000],
            16_000,
        ))
    }

    pub(super) fn run(cancel_on: Option<usize>) {
        let (engine, _tmp) = crate::test_support::rnnt_engine();
        let mut guard = engine.pool.checkout_blocking().unwrap();
        let calls = Arc::new(Mutex::new(Vec::new()));
        let abort = Arc::new(AtomicBool::new(false));
        guard.encoder = Box::new(Encoder {
            calls: calls.clone(),
            cancel_on,
        });
        guard.joiner = Some(Box::new(Joiner {
            emitted: Mutex::new(HashSet::new()),
            abort: abort.clone(),
        }));
        let snapshot = Arc::new(crate::inference::TranscriptSnapshot::default());
        let progress = Arc::new(AtomicU64::new(0));
        let req = TranscribeRequest::new(TranscribeSource::Bytes(audio()))
            .with_file_zero_context(true)
            .with_abort(Some(abort))
            .with_partial(Some(snapshot.clone()))
            .with_progress(Some(progress.clone()));
        let result = engine.transcribe_request(req, &mut guard);
        let partial = snapshot.get().expect("first complete window");
        if let Some(call) = cancel_on {
            assert!(matches!(result, Err(GigasttError::Cancelled)));
            assert_eq!(calls.lock().unwrap().len(), call);
            assert_eq!(partial.words.len(), 1);
            assert_eq!(partial.words[0].start, 2.0);
            assert_eq!(progress.load(Ordering::Acquire), 384_000);
        } else {
            check_fallback(
                result.expect("fallback succeeds"),
                &partial.words,
                &calls.lock().unwrap(),
                &progress,
            );
        }
    }
    fn check_fallback(
        result: TranscribeResult,
        words: &[WordInfo],
        calls: &[i64],
        progress: &AtomicU64,
    ) {
        assert_eq!(result.duration_s, 46.);
        assert_eq!(calls.len(), 3);
        assert_eq!(calls[0], calls[1]);
        assert!(calls[2] < calls[1], "fallback must encode physical audio");
        assert_eq!(words.len(), 2);
        assert_eq!(words[0].start, 2.0);
        assert_eq!(words[1].start, 26.0);
        assert_eq!(
            serde_json::to_value(words).unwrap(),
            serde_json::to_value(&result.words).unwrap()
        );
        assert_eq!(progress.load(Ordering::Acquire), 736_000);
    }
}
