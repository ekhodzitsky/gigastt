//! Nonblocking batch-pool scheduling for long-form recognition.
use super::*;

struct OwnedWindow {
    start_sample: usize,
    samples: Vec<f32>,
}

impl OwnedWindow {
    // Release the rolling PCM buffer before peeking the following window.
    fn next(windows: &mut dyn PcmWindows) -> Result<Option<Self>, GigasttError> {
        Ok(windows.next_window()?.map(|w| Self {
            start_sample: w.start_sample,
            samples: w.samples.to_vec(),
        }))
    }

    fn borrowed(&self) -> PcmWindow<'_> {
        PcmWindow {
            start_sample: self.start_sample,
            samples: &self.samples,
        }
    }
}

impl WordDecoder<'_> {
    pub(super) fn maybe_parallel(
        mut self,
        windows: &mut dyn PcmWindows,
        cap: usize,
    ) -> Result<Vec<WordInfo>, GigasttError> {
        let mut transcript = WindowTranscript::default();
        let Some(first) = OwnedWindow::next(windows)? else {
            return Ok(Vec::new());
        };
        self.ctl.check_abort()?;
        let Some(second) = OwnedWindow::next(windows)? else {
            self.finish_owned(windows, &mut transcript, &first)?;
            return Ok(transcript.words);
        };

        // A closed pool means shutdown, not a request to continue serially.
        let extras = self
            .engine
            .pool_for_batch()
            .try_checkout_n(cap.saturating_sub(1))
            .map_err(|PoolError::Closed| GigasttError::Cancelled)?;
        if extras.is_empty() {
            tracing::debug!(target: "gigastt_core::inference::engine::words",
                cap,
                "long-form window-parallel requested; no idle extra slot, serial"
            );
            self.finish_owned(windows, &mut transcript, &first)?;
            self.finish_owned(windows, &mut transcript, &second)?;
            return self.serial(windows, transcript);
        }
        tracing::info!(target: "gigastt_core::inference::engine::words", slots = 1 + extras.len(), "long-form window-parallel decode");
        self.parallel(windows, vec![first, second], extras)
    }

    fn finish_owned(
        &mut self,
        windows: &dyn PcmWindows,
        transcript: &mut WindowTranscript,
        window: &OwnedWindow,
    ) -> Result<(), GigasttError> {
        let retained = self.finish(transcript, window.borrowed())?;
        transcript.publish(windows, self.ctl, retained)
    }

    fn parallel(
        self,
        windows: &mut dyn PcmWindows,
        mut pending: Vec<OwnedWindow>,
        mut extras: Vec<PoolGuard<SessionTriplet>>,
    ) -> Result<Vec<WordInfo>, GigasttError> {
        let slots = 1 + extras.len();
        let worker = self.worker();
        let mut transcript = WindowTranscript::default();
        loop {
            self.ctl.check_abort()?;
            while pending.len() < slots {
                self.ctl.check_abort()?;
                let Some(window) = OwnedWindow::next(windows)? else {
                    break;
                };
                pending.push(window);
            }
            if pending.is_empty() {
                return Ok(transcript.words);
            }
            // Return idle slots before running a short final wave. Pulling
            // from the container may have taken long enough for cancellation.
            extras.truncate(pending.len().saturating_sub(1));
            self.ctl.check_abort()?;
            let decoded = worker.wave(&pending, self.triplet, &mut extras)?;
            let retained = transcript.stitch_wave(&pending, decoded, self.ctl);
            transcript.publish(windows, self.ctl, retained)?;
            pending.clear();
        }
    }
}

impl WindowTranscript {
    fn stitch_wave(
        &mut self,
        wave: &[OwnedWindow],
        decoded: Vec<WindowDecode>,
        ctl: DecodeControls<'_>,
    ) -> usize {
        let mut retained = self.words.len();
        for (window, decoded) in wave.iter().zip(decoded) {
            let start = window.start_sample;
            let span = start..start + window.samples.len();
            retained = retained.min(self.stitch(span, decoded.words, ctl));
            if !decoded.completed {
                break;
            }
        }
        retained
    }
}

impl WindowWorker<'_> {
    fn wave(
        self,
        wave: &[OwnedWindow],
        primary: &mut SessionTriplet,
        extras: &mut [PoolGuard<SessionTriplet>],
    ) -> Result<Vec<WindowDecode>, GigasttError> {
        debug_assert!(!wave.is_empty());
        // A short zip would silently discard audio.
        if wave.len() > 1 + extras.len() {
            return Err(GigasttError::Inference {
                source: anyhow::anyhow!("window-parallel decode ran out of session triplets")
                    .into(),
            });
        }
        if wave.len() == 1 {
            return Ok(vec![self.decode(wave[0].borrowed(), primary, false)?]);
        }
        std::thread::scope(|scope| {
            let slots = std::iter::once(primary).chain(extras.iter_mut().map(|g| &mut **g));
            let handles = wave
                .iter()
                .zip(slots)
                .map(|(window, slot)| {
                    scope.spawn(move || self.decode(window.borrowed(), slot, false))
                })
                .collect();
            join_wave(handles)
        })
    }
}

// Always join siblings, even after an error or panic. Otherwise thread::scope
// may panic during teardown and obscure the first error in source order.
fn join_wave(
    handles: Vec<std::thread::ScopedJoinHandle<'_, Result<WindowDecode, GigasttError>>>,
) -> Result<Vec<WindowDecode>, GigasttError> {
    let mut words = Vec::with_capacity(handles.len());
    let mut first_err = None;
    for handle in handles {
        let result = handle.join();
        if first_err.is_some() {
            continue;
        }
        match result {
            Ok(Ok(decoded)) => words.push(decoded),
            Ok(Err(error)) => first_err = Some(error),
            Err(_) => {
                first_err = Some(GigasttError::Inference {
                    source: anyhow::anyhow!("window decode thread panicked").into(),
                });
            }
        }
    }
    match first_err {
        Some(error) => Err(error),
        None => Ok(words),
    }
}
