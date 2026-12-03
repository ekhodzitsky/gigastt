//! Bounded native mono file decoding for explicit v4 requests.

use super::{
    LanguageHint, MultilingualV2Engine, V4Engine, V4Pcm, V4Transcription, V4VadTranscription,
    decode,
};
use crate::inference::v4::{GIGAAM_VAD_MAX_INPUT_SECONDS, GigaamVad};
use crate::{error::GigasttError, inference::audio, model::TranscriptStyle};
use bytes::Bytes;
use std::{
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
};

const FULL_CONTEXT_SECONDS: f64 = 30.0;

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
    if pcm.len() > audio::max_samples_for_secs(Some(limit), 16_000) {
        return Err(GigasttError::AudioTooLong {
            observed_secs: pcm.len() as f64 / 16_000.0,
            limit_secs: limit,
        });
    }
    if pcm.len() < 320 {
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
mod tests {
    use super::*;

    #[test]
    #[cfg(not(miri))]
    #[ignore = "local exact Multilingual-v2 wave files; decode only, no sessions or inference"]
    fn test_multilingual_public_route_pcm_matches_archived_oracle() {
        use super::super::oracle::digest;
        let manifest = std::env::var_os("GIGASTT_MULTILINGUAL_ORACLE").expect("oracle manifest");
        let source: serde_json::Value =
            serde_json::from_slice(&std::fs::read(manifest).unwrap()).unwrap();
        let checked = [
            "ru_short_ru_en",
            "en_short_en",
            "kk_kk",
            "ky_ky",
            "uz_uz",
            "ru_short_ru",
        ];
        for id in checked {
            let c = source["cases"]
                .as_array()
                .unwrap()
                .iter()
                .find(|c| c["fixture"]["id"] == id)
                .unwrap();
            let f = &c["fixture"];
            let path = Path::new(f["source_wav"].as_str().unwrap());
            let raw = std::fs::read(path).unwrap();
            assert_eq!(digest(&raw), f["source_wav_sha256"].as_str().unwrap());
            let actual_file = decode_file(path, None, None).unwrap();
            let actual_bytes = decode_bytes(Bytes::from(raw), None, None).unwrap();
            let bits = |data: Vec<f32>| {
                data.into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect::<Vec<_>>()
            };
            assert_eq!(actual_file.len(), f["samples"].as_u64().unwrap() as usize);
            let a = bits(actual_file);
            let b = bits(actual_bytes);
            assert_eq!(a, b);
            assert_eq!(digest(&a), f["pcm_sha256"].as_str().unwrap(), "{id}");
        }
    }

    #[test]
    fn test_v4_file_limit_never_exceeds_full_context() {
        assert_eq!(effective_limit(None, FULL_CONTEXT_SECONDS).unwrap(), 30.0);
        assert_eq!(
            effective_limit(Some(50.0), FULL_CONTEXT_SECONDS).unwrap(),
            30.0
        );
        assert_eq!(
            effective_limit(Some(1.25), FULL_CONTEXT_SECONDS).unwrap(),
            1.25
        );
        for limit in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                effective_limit(Some(limit), FULL_CONTEXT_SECONDS),
                Err(GigasttError::InvalidInput { .. })
            ));
        }
    }

    #[test]
    fn test_v4_vad_bounded_bytes_and_cancel() {
        let ceiling = GIGAAM_VAD_MAX_INPUT_SECONDS as f64;
        let samples = vec![0.25; crate::inference::v4::GIGAAM_VAD_MAX_INPUT_SAMPLES];
        let wav = Bytes::from(audio::encode_wav_pcm16(&samples, 16_000));
        let decoded = decode_bytes_bounded(wav.clone(), None, ceiling, None).unwrap();
        assert_eq!(decoded.len(), samples.len());
        assert!(decoded.iter().all(|&sample| sample == 0.25));
        assert!(matches!(
            decode_bytes_bounded(wav.clone(), Some(60.0), ceiling, None),
            Err(GigasttError::AudioTooLong { limit_secs, .. }) if limit_secs == 60.0
        ));
        let over = Bytes::from(audio::encode_wav_pcm16(
            &vec![0.0; samples.len() + 1],
            16_000,
        ));
        assert!(matches!(
            decode_bytes_bounded(over, Some(200.0), ceiling, None),
            Err(GigasttError::AudioTooLong { limit_secs, .. }) if limit_secs == ceiling
        ));
        assert!(matches!(
            decode_bytes_bounded(wav, None, ceiling, Some(&AtomicBool::new(true))),
            Err(GigasttError::Cancelled)
        ));
    }

    #[test]
    fn test_v4_native_file_decode_exact_pcm_and_typed_budget() {
        let samples = vec![0.25; 320];
        let wav = audio::encode_wav_pcm16(&samples, 16_000);
        let actual = decode_bytes(Bytes::from(wav.clone()), None, None).unwrap();
        assert_eq!(actual, samples);
        assert!(matches!(
            decode_bytes(Bytes::from(wav), Some(0.01), None),
            Err(GigasttError::AudioTooLong { limit_secs, .. }) if limit_secs == 0.01
        ));
        let over = audio::encode_wav_pcm16(&vec![0.0; 480_001], 16_000);
        assert!(matches!(
            decode_bytes(Bytes::from(over), None, None),
            Err(GigasttError::AudioTooLong { limit_secs, .. }) if limit_secs == 30.0
        ));
        assert!(matches!(
            decode_bytes(Bytes::from_static(b"invalid audio"), None, None),
            Err(GigasttError::InvalidAudio { .. })
        ));
    }

    #[test]
    fn test_v4_file_post_resample_limit_and_cancel() {
        assert_eq!(
            finish_decoded(vec![0.0; 480_000], 30.0, None)
                .unwrap()
                .len(),
            480_000
        );
        assert!(matches!(
            finish_decoded(vec![0.0; 480_001], 30.0, None),
            Err(GigasttError::AudioTooLong { limit_secs, .. }) if limit_secs == 30.0
        ));
        assert!(matches!(
            finish_decoded(vec![0.0; 319], 30.0, None),
            Err(GigasttError::InvalidAudio { .. })
        ));
        let cancelled = AtomicBool::new(true);
        assert!(matches!(
            decode_bytes(Bytes::from_static(b"invalid"), None, Some(&cancelled)),
            Err(GigasttError::Cancelled)
        ));
        assert!(matches!(
            decode_file(Path::new("/not/a/real/audio/file"), None, Some(&cancelled)),
            Err(GigasttError::Cancelled)
        ));
        assert!(matches!(
            finish_decoded(vec![0.0; 320], 30.0, Some(&cancelled)),
            Err(GigasttError::Cancelled)
        ));
    }

    #[test]
    fn test_v4_native_file_and_bytes_decode_match() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("audio.wav");
        let wav = audio::encode_wav_pcm16(&[0.25; 320], 16_000);
        std::fs::write(&path, &wav).unwrap();
        assert_eq!(
            decode_file(&path, None, None).unwrap(),
            decode_bytes(Bytes::from(wav), None, None).unwrap()
        );
    }
}
