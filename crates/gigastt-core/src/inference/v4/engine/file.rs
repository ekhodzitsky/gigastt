//! Bounded native mono file decoding for explicit v4 requests.

use super::{
    LanguageHint, MultilingualV2Engine, V4Engine, V4Pcm, V4Transcription, V4VadTranscription,
    decode,
};
use crate::inference::v4::{
    FULL_CONTEXT_SECONDS, GIGAAM_VAD_MAX_INPUT_SECONDS, GigaamVad, SAMPLE_RATE,
};
use crate::{error::GigasttError, inference::audio, model::TranscriptStyle};
use bytes::Bytes;
use std::{
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
};

fn effective_limit(requested: Option<f64>, ceiling: f64) -> Result<f64, GigasttError> {
    match requested {
        None => Ok(ceiling),
        Some(limit) if limit.is_finite() && limit > 0.0 => Ok(limit.min(ceiling)),
        Some(_) => Err(GigasttError::InvalidInput {
            message: "v4 audio duration limit must be finite and positive".into(),
        }),
    }
}

fn finish_decoded(
    pcm: Vec<f32>,
    limit: f64,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<f32>, GigasttError> {
    decode::check_cancel(cancel)?;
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

pub(super) fn decode_file(
    path: &Path,
    max_audio_secs: Option<f64>,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<f32>, GigasttError> {
    decode::check_cancel(cancel)?;
    let limit = effective_limit(max_audio_secs, FULL_CONTEXT_SECONDS)?;
    decode_file_bounded(path, limit, cancel)
}

pub(super) fn decode_file_bounded(
    path: &Path,
    limit: f64,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<f32>, GigasttError> {
    let path = path.to_str().ok_or_else(|| GigasttError::InvalidInput {
        message: "audio path must be valid UTF-8".into(),
    })?;
    let abort = cancel.map(|flag| move || flag.load(Ordering::Relaxed));
    let pcm = audio::decode_audio_file_with_abort(
        path,
        Some(limit),
        abort
            .as_ref()
            .map(|abort| abort as &(dyn Fn() -> bool + Sync)),
    )
    .map_err(audio::decode_error)?;
    finish_decoded(pcm, limit, cancel)
}

pub(super) fn decode_bytes(
    bytes: Bytes,
    max_audio_secs: Option<f64>,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<f32>, GigasttError> {
    decode_bytes_bounded(bytes, max_audio_secs, FULL_CONTEXT_SECONDS, cancel)
}

fn decode_bytes_bounded(
    bytes: Bytes,
    max_audio_secs: Option<f64>,
    ceiling: f64,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<f32>, GigasttError> {
    decode::check_cancel(cancel)?;
    let limit = effective_limit(max_audio_secs, ceiling)?;
    let abort = cancel.map(|flag| move || flag.load(Ordering::Relaxed));
    let pcm = audio::decode_audio_bytes_with_abort(
        bytes,
        Some(limit),
        abort
            .as_ref()
            .map(|abort| abort as &(dyn Fn() -> bool + Sync)),
    )
    .map_err(audio::decode_error)?;
    finish_decoded(pcm, limit, cancel)
}

impl V4Engine {
    /// Decode a supported container to native mono 16 kHz PCM and recognize
    /// one explicit style. Whole-context v4 is limited to 30 seconds, with
    /// no implicit long-form splitting, raw codec or channel-separation mode.
    pub fn transcribe_file(
        &self,
        path: &Path,
        style: TranscriptStyle,
        cancel: Option<&AtomicBool>,
    ) -> Result<V4Transcription, GigasttError> {
        self.transcribe_file_with_limit(path, style, cancel, None)
    }

    /// Like [Self::transcribe_file], with an additional positive finite duration
    /// limit. The requested limit can lower but never raise the 30-second cap.
    pub fn transcribe_file_with_limit(
        &self,
        path: &Path,
        style: TranscriptStyle,
        cancel: Option<&AtomicBool>,
        max_audio_secs: Option<f64>,
    ) -> Result<V4Transcription, GigasttError> {
        let pcm = decode_file(path, max_audio_secs, cancel)?;
        self.transcribe(V4Pcm::full(&pcm), style, cancel)
    }

    /// Decode a bounded file and use the explicit GigaAM VAD profile. This
    /// does not alter the 30-second ordinary file API or any streaming path.
    pub fn transcribe_file_with_gigaam_vad(
        &self,
        path: &Path,
        style: TranscriptStyle,
        vad: &GigaamVad,
        cancel: Option<&AtomicBool>,
    ) -> Result<V4VadTranscription, GigasttError> {
        decode::check_cancel(cancel)?;
        let limit = GIGAAM_VAD_MAX_INPUT_SECONDS as f64;
        let pcm = decode_file_bounded(path, limit, cancel)?;
        self.transcribe_with_gigaam_vad(&pcm, style, vad, cancel)
    }

    /// Decode a shared container buffer without cloning encoded bytes, then
    /// recognize one explicit style under the same whole-context limit.
    pub fn transcribe_bytes(
        &self,
        bytes: Bytes,
        style: TranscriptStyle,
        cancel: Option<&AtomicBool>,
    ) -> Result<V4Transcription, GigasttError> {
        self.transcribe_bytes_with_limit(bytes, style, cancel, None)
    }

    /// Like [Self::transcribe_bytes], with an additional lower duration limit.
    /// The source-frame decode budget and actual 16 kHz PCM length are checked
    /// before model inference. Cancellation is cooperative at decode/native
    /// inference boundaries; no partial transcript is returned on error.
    pub fn transcribe_bytes_with_limit(
        &self,
        bytes: Bytes,
        style: TranscriptStyle,
        cancel: Option<&AtomicBool>,
        max_audio_secs: Option<f64>,
    ) -> Result<V4Transcription, GigasttError> {
        let pcm = decode_bytes(bytes, max_audio_secs, cancel)?;
        self.transcribe(V4Pcm::full(&pcm), style, cancel)
    }

    /// Decode a shared container buffer and transcribe the GigaAM VAD regions
    /// in raw style on the original source timeline. A positive finite
    /// duration limit may lower the 120-second source cap. Cancellation
    /// returns no partial result.
    pub fn transcribe_bytes_with_gigaam_vad(
        &self,
        bytes: Bytes,
        vad: &GigaamVad,
        cancel: Option<&AtomicBool>,
        max_audio_secs: Option<f64>,
    ) -> Result<V4VadTranscription, GigasttError> {
        let pcm = decode_bytes_bounded(
            bytes,
            max_audio_secs,
            GIGAAM_VAD_MAX_INPUT_SECONDS as f64,
            cancel,
        )?;
        self.transcribe_with_gigaam_vad(&pcm, TranscriptStyle::Raw, vad, cancel)
    }
}

impl MultilingualV2Engine {
    /// Decode a supported container to mono 16 kHz and recognize one style
    /// with the supplied conditioning hint, without automatic file splitting.
    pub fn transcribe_file(
        &self,
        path: &Path,
        style: TranscriptStyle,
        language: LanguageHint,
        cancel: Option<&AtomicBool>,
    ) -> Result<V4Transcription, GigasttError> {
        let pcm = decode_file(path, None, cancel)?;
        self.transcribe(V4Pcm::full(&pcm), style, language, cancel)
    }

    /// Like [Self::transcribe_file], taking an owned/shared container buffer.
    pub fn transcribe_bytes(
        &self,
        bytes: Bytes,
        style: TranscriptStyle,
        language: LanguageHint,
        cancel: Option<&AtomicBool>,
    ) -> Result<V4Transcription, GigasttError> {
        self.transcribe_bytes_with_limit(bytes, style, language, cancel, None)
    }

    /// Like [Self::transcribe_bytes], allowing the operator to lower the
    /// 30-second whole-context cap before decoding or calling the model.
    pub fn transcribe_bytes_with_limit(
        &self,
        bytes: Bytes,
        style: TranscriptStyle,
        language: LanguageHint,
        cancel: Option<&AtomicBool>,
        max_audio_secs: Option<f64>,
    ) -> Result<V4Transcription, GigasttError> {
        let pcm = decode_bytes(bytes, max_audio_secs, cancel)?;
        self.transcribe(V4Pcm::full(&pcm), style, language, cancel)
    }
}

#[cfg(test)]
mod tests;
