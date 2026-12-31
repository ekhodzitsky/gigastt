//! Cancellation and duration checks shared by v4 audio inputs.
use crate::error::GigasttError;
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(feature = "file-decode")]
use {super::SAMPLE_RATE, crate::inference::audio};

pub(super) fn check_cancel(cancel: Option<&AtomicBool>) -> Result<(), GigasttError> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        Err(GigasttError::Cancelled)
    } else {
        Ok(())
    }
}

#[cfg(feature = "file-decode")]
pub(super) fn effective_limit(requested: Option<f64>, ceiling: f64) -> Result<f64, GigasttError> {
    match requested {
        None => Ok(ceiling),
        Some(limit) if limit.is_finite() && limit > 0.0 => Ok(limit.min(ceiling)),
        Some(_) => Err(GigasttError::InvalidInput {
            message: "v4 audio duration limit must be finite and positive".into(),
        }),
    }
}

#[cfg(feature = "file-decode")]
pub(super) fn finish_decoded(
    pcm: Vec<f32>,
    limit: f64,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<f32>, GigasttError> {
    check_cancel(cancel)?;
    if pcm.len() > audio::max_samples_for_secs(Some(limit), SAMPLE_RATE as u32) {
        return Err(GigasttError::AudioTooLong {
            observed_secs: pcm.len() as f64 / SAMPLE_RATE as f64,
            limit_secs: limit,
        });
    }
    if pcm.len() < crate::inference::N_FFT {
        return Err(GigasttError::InvalidAudio {
            reason: "v4 requires at least one complete 320-sample window".into(),
        });
    }
    Ok(pcm)
}
