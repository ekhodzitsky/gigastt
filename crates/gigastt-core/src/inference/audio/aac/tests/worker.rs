use super::*;

fn block(id: usize, frames: usize) -> AacBlock {
    AacBlock {
        frames,
        samples: vec![id as f32, -0.0],
        rate: 48_000,
        channels: 1,
    }
}
fn worker(count: usize, tail: bool, fail: bool) -> Worker {
    let (tx, rx) = mpsc::sync_channel(WORKER_MESSAGE_CAPACITY);
    let join = thread::spawn(move || {
        let mut sender = BlockSender::new(tx);
        for i in 0..count {
            if sender.send(block(i, BATCH_FRAMES)).is_err() {
                return;
            }
        }
        let result = if fail {
            Err(AacError::decode("original decoder failure"))
        } else {
            Ok(())
        };
        sender.finish(result, tail.then(|| block(count, 137)));
    });
    Worker {
        rx: Some(rx),
        join: Some(join),
        pending: None,
    }
}

#[test]
fn test_aac_worker_packets_preserve_odd_even_full_partial_eof() {
    for count in 0..6 {
        for tail in [false, true] {
            let mut worker = worker(count, tail, false);
            for i in 0..count + usize::from(tail) {
                let actual = worker.recv().unwrap().unwrap();
                assert_eq!(actual.frames, if i < count { BATCH_FRAMES } else { 137 });
                assert_eq!(
                    actual
                        .samples
                        .iter()
                        .map(|s| s.to_bits())
                        .collect::<Vec<_>>(),
                    [i as f32, -0.0].map(f32::to_bits)
                );
            }
            assert!(worker.recv().unwrap().is_none());
        }
    }
}

#[test]
fn test_aac_worker_packets_flush_completed_blocks_before_typed_error() {
    for count in 0..6 {
        let mut worker = worker(count, true, true);
        for i in 0..count {
            assert_eq!(worker.recv().unwrap().unwrap().samples[0], i as f32);
        }
        let error = worker.recv().err().unwrap();
        assert!(error.downcast_ref::<AacError>().is_some());
        assert!(error.to_string().contains("original decoder failure"));
        assert!(
            worker.recv().unwrap().is_none(),
            "partial tail must be discarded"
        );
    }
}

#[test]
fn test_aac_worker_packets_keep_first_block_immediate_and_drop_unblocks_sender() {
    let mut worker = worker(1000, true, false);
    assert_eq!(worker.recv().unwrap().unwrap().samples[0], 0.0);
    assert!(worker.pending.is_none(), "the first block is sent alone");
    let (done, completion) = mpsc::channel();
    thread::spawn(move || {
        drop(worker);
        done.send(()).unwrap();
    });
    completion
        .recv_timeout(std::time::Duration::from_secs(5))
        .unwrap();
}

#[test]
fn test_aac_worker_packet_queue_has_explicit_two_block_bound() {
    let (tx, _rx) = mpsc::sync_channel::<Result<WorkerPacket>>(WORKER_MESSAGE_CAPACITY);
    assert!(
        tx.try_send(Ok((block(0, BATCH_FRAMES), Some(block(1, BATCH_FRAMES)))))
            .is_ok()
    );
    assert!(matches!(
        tx.try_send(Ok((block(2, BATCH_FRAMES), None))),
        Err(mpsc::TrySendError::Full(_))
    ));
}
