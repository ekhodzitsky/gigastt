mod audio;
mod recovery;
use super::configure::{ConfigureError, validate_configure};
use super::*;
#[cfg(feature = "diarization-runtime")]
use super::{
    configure::initialize_stream_state,
    recovery::{reconfigure_before_audio, transfer_session_settings},
};
use std::sync::atomic::{AtomicBool, Ordering};
use tokio_util::sync::CancellationToken;

#[derive(Default)]
struct Signals {
    abort: Arc<AtomicBool>,
    partial: Arc<gigastt_core::inference::TranscriptSnapshot>,
    shutdown: CancellationToken,
    disconnected: CancellationToken,
}

impl Signals {
    fn control(&self, timeout_secs: u64, lifetime: u64) -> StreamControl<'_> {
        StreamControl {
            abort: &self.abort,
            partial: &self.partial,
            shutdown: &self.shutdown,
            disconnected: &self.disconnected,
            timeout_secs,
            deadline: tokio::time::Instant::now() + std::time::Duration::from_secs(lifetime),
        }
    }
}

#[cfg(feature = "diarization-runtime")]
struct LoadedState(Arc<AtomicBool>);
#[cfg(feature = "diarization-runtime")]
impl Drop for LoadedState {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

#[cfg(feature = "diarization-runtime")]
#[tokio::test]
async fn test_configure_initialization_cancellation_drops_detached_result() {
    for disconnect in [false, true] {
        let signals = Signals::default();
        let control = signals.control(0, 10);
        let token = if disconnect {
            &signals.disconnected
        } else {
            &signals.shutdown
        };
        let dropped = Arc::new(AtomicBool::new(false));
        let loaded = LoadedState(Arc::clone(&dropped));
        let (started, ready) = tokio::sync::oneshot::channel();
        let (release, gate) = std::sync::mpsc::channel();
        let cancel = async {
            ready.await.unwrap();
            token.cancel();
        };
        let initialize = initialize_stream_state(
            move || {
                let _ = started.send(());
                let _ = gate.recv_timeout(std::time::Duration::from_secs(2));
                loaded
            },
            &control,
        );
        let (result, ()) = tokio::join!(initialize, cancel);
        assert!(
            matches!(result, Err(StreamAbort::Cancelled)) && disconnect
                || matches!(result, Err(StreamAbort::Shutdown)) && !disconnect
        );
        assert!(
            !dropped.load(Ordering::Relaxed),
            "native load still owns its result"
        );
        release.send(()).unwrap();
        wait_for_drop(&dropped).await;
    }
}

#[tokio::test(start_paused = true)]
async fn test_stream_abort_sources_stop_in_flight_work() {
    for expected in [
        StreamAbort::Timeout,
        StreamAbort::Shutdown,
        StreamAbort::Cancelled,
        StreamAbort::SessionLimit,
    ] {
        let signals = Signals::default();
        let (tx, rx) = tokio::sync::oneshot::channel();
        let flag = signals.abort.clone();
        let handle = tokio::spawn(async move {
            while !flag.load(Ordering::Relaxed) {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
            let _ = tx.send(());
        });
        let control = match expected {
            StreamAbort::Timeout => signals.control(1, 3600),
            StreamAbort::SessionLimit => signals.control(0, 1),
            StreamAbort::Shutdown | StreamAbort::Cancelled => {
                if expected == StreamAbort::Shutdown {
                    signals.shutdown.cancel();
                } else {
                    signals.disconnected.cancel();
                }
                signals.control(0, 3600)
            }
        };
        assert_eq!(await_decode(handle, &control).await.unwrap_err(), expected);
        assert!(signals.abort.load(Ordering::Relaxed));
        tokio::time::timeout(std::time::Duration::from_secs(1), rx)
            .await
            .unwrap()
            .unwrap();
    }
}

#[cfg(feature = "diarization-runtime")]
async fn wait_for_drop(dropped: &AtomicBool) {
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while !dropped.load(Ordering::Relaxed) {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
}
