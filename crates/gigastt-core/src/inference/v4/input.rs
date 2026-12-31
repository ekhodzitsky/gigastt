//! Cancellation and duration checks shared by v4 audio inputs.
use crate::error::GigasttError;
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(feature = "file-decode")]
use {super::SAMPLE_RATE, crate::inference::audio, bytes::Bytes, std::path::Path};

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
type PcmResult = Result<Vec<f32>, GigasttError>;

#[cfg(feature = "file-decode")]
pub(super) fn finish_decoded(pcm: Vec<f32>, limit: f64, cancel: Option<&AtomicBool>) -> PcmResult {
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

#[cfg(feature = "file-decode")]
pub(super) enum Input<'a> {
    Path(&'a Path),
    Bytes(Bytes),
}

#[cfg(feature = "file-decode")]
impl Input<'_> {
    pub(super) fn full(self, limit: Option<f64>, cancel: Option<&AtomicBool>) -> PcmResult {
        self.decode(limit, super::FULL_CONTEXT_SECONDS, cancel)
    }

    pub(super) fn vad(self, limit: Option<f64>, cancel: Option<&AtomicBool>) -> PcmResult {
        self.decode(limit, super::GIGAAM_VAD_MAX_INPUT_SECONDS as f64, cancel)
    }

    fn decode(
        self,
        max_audio_secs: Option<f64>,
        ceiling: f64,
        cancel: Option<&AtomicBool>,
    ) -> PcmResult {
        check_cancel(cancel)?;
        let limit = effective_limit(max_audio_secs, ceiling)?;
        let abort = cancel.map(|flag| move || flag.load(Ordering::Relaxed));
        let abort = abort
            .as_ref()
            .map(|check| check as &(dyn Fn() -> bool + Sync));
        let pcm = match self {
            Self::Path(path) => {
                let path = path.to_str().ok_or_else(|| GigasttError::InvalidInput {
                    message: "audio path must be valid UTF-8".into(),
                })?;
                audio::decode_audio_file_with_abort(path, Some(limit), abort)
            }
            Self::Bytes(bytes) => audio::decode_audio_bytes_with_abort(bytes, Some(limit), abort),
        }
        .map_err(audio::decode_error)?;
        finish_decoded(pcm, limit, cancel)
    }
}
