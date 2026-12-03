//! Separate optional full-context v4 binding.

use crate::Word;
use std::sync::Arc;

#[cfg(all(
    feature = "v4-mkl",
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
))]
use {
    crate::word_from,
    gigastt_core::{
        inference::{
            WordInfo,
            v4::{
                LanguageHint, MultilingualV2Engine, V4CtcEngine, V4Engine as CoreV4Engine,
                V4Token as CoreV4Token,
            },
        },
        model::TranscriptStyle,
    },
    std::{fmt::Display, path::Path},
};

/// Errors specific to the separate v4 API; the existing v3 error enum is unchanged.
#[derive(Debug, thiserror::Error, uniffi::Error)]
pub enum V4BindingError {
    /// The backend is unavailable in this build or on this target.
    #[error("v4 requires a Linux x86-64 GNU build with v4-mkl")]
    UnsupportedCapability,
    /// An explicit caller argument is invalid.
    #[error("invalid argument: {msg}")]
    InvalidArgument { msg: String },
    /// The verified pack or required trusted local MKL runtime cannot be loaded.
    #[error("v4 model not found or failed to load: {msg}")]
    ModelNotFound { msg: String },
    /// Audio is invalid or cannot be decoded.
    #[error("invalid audio: {msg}")]
    InvalidAudio { msg: String },
    /// The audio exceeds the effective full-context duration limit.
    #[error("audio exceeds the v4 duration limit ({limit_secs}s)")]
    AudioTooLong { observed_secs: f64, limit_secs: f64 },
    /// Native inference failed.
    #[error("inference failed: {msg}")]
    Inference { msg: String },
}

#[cfg(all(
    feature = "v4-mkl",
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
))]
impl From<gigastt_core::error::GigasttError> for V4BindingError {
    fn from(error: gigastt_core::error::GigasttError) -> Self {
        use gigastt_core::error::GigasttError as Core;
        match error {
            e @ Core::ModelLoad { .. } => Self::ModelNotFound {
                msg: format!(
                    "{e}; check the exact versioned v4 pack and trusted local MKL runtime"
                ),
            },
            Core::InvalidInput { message } => Self::InvalidArgument { msg: message },
            Core::InvalidAudio { reason } => Self::InvalidAudio { msg: reason },
            Core::AudioTooLong {
                observed_secs,
                limit_secs,
            } => Self::AudioTooLong {
                observed_secs,
                limit_secs,
            },
            e => Self::Inference { msg: e.to_string() },
        }
    }
}

/// Whether the optional v4 backend is available in this binding build.
#[uniffi::export]
pub fn v4_supported() -> bool {
    cfg!(all(
        feature = "v4-mkl",
        target_os = "linux",
        target_arch = "x86_64",
        target_env = "gnu"
    ))
}

/// Exact emitted v4 token metadata. Confidence is a model score, not calibration.
#[derive(uniffi::Record)]
pub struct V4Token {
    pub id: u32,
    pub frame: u32,
    pub confidence: f64,
}

/// Full-context v4 result, with literal decoded text separate from word groups.
#[derive(uniffi::Record)]
pub struct V4Transcript {
    pub style: String,
    pub text: String,
    pub words: Vec<Word>,
    pub tokens: Vec<V4Token>,
    pub duration_s: f64,
    pub confidence: Option<f32>,
}

#[cfg(all(
    feature = "v4-mkl",
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
))]
enum FileEngine {
    Rnnt(CoreV4Engine),
    Ctc(V4CtcEngine),
    MultilingualV2 {
        engine: MultilingualV2Engine,
        hint: LanguageHint,
    },
}

/// Explicit local GigaAM FP32 CPU file engine.
#[derive(uniffi::Object)]
pub struct V4Engine {
    #[cfg(all(
        feature = "v4-mkl",
        target_os = "linux",
        target_arch = "x86_64",
        target_env = "gnu"
    ))]
    inner: FileEngine,
    #[cfg(all(
        feature = "v4-mkl",
        target_os = "linux",
        target_arch = "x86_64",
        target_env = "gnu"
    ))]
    style: TranscriptStyle,
}

#[uniffi::export]
impl V4Engine {
    /// Load the bilingual RNNT pack with the explicit trusted local MKL runtime.
    #[uniffi::constructor]
    pub fn new(
        pack_dir: String,
        mkl_runtime_dir: String,
        style: String,
    ) -> Result<Arc<Self>, V4BindingError> {
        #[cfg(all(
            feature = "v4-mkl",
            target_os = "linux",
            target_arch = "x86_64",
            target_env = "gnu"
        ))]
        {
            let style = style.parse().map_err(invalid_argument)?;
            let engine = CoreV4Engine::load(Path::new(&pack_dir), Path::new(&mkl_runtime_dir))?;
            Ok(Arc::new(Self {
                inner: FileEngine::Rnnt(engine),
                style,
            }))
        }
        #[cfg(not(all(
            feature = "v4-mkl",
            target_os = "linux",
            target_arch = "x86_64",
            target_env = "gnu"
        )))]
        {
            let _ = (pack_dir, mkl_runtime_dir, style);
            Err(V4BindingError::UnsupportedCapability)
        }
    }

    /// Load the bilingual CTC pack with the explicit trusted local MKL runtime.
    #[uniffi::constructor]
    pub fn load_ctc(
        pack_dir: String,
        mkl_runtime_dir: String,
        style: String,
    ) -> Result<Arc<Self>, V4BindingError> {
        #[cfg(all(
            feature = "v4-mkl",
            target_os = "linux",
            target_arch = "x86_64",
            target_env = "gnu"
        ))]
        {
            let style = style.parse().map_err(invalid_argument)?;
            let engine = V4CtcEngine::load(Path::new(&pack_dir), Path::new(&mkl_runtime_dir))?;
            Ok(Arc::new(Self {
                inner: FileEngine::Ctc(engine),
                style,
            }))
        }
        #[cfg(not(all(
            feature = "v4-mkl",
            target_os = "linux",
            target_arch = "x86_64",
            target_env = "gnu"
        )))]
        {
            let _ = (pack_dir, mkl_runtime_dir, style);
            Err(V4BindingError::UnsupportedCapability)
        }
    }

    /// Load the Multilingual-v2 RNNT pack with a fixed language hint.
    #[uniffi::constructor(default(language_hint = None))]
    pub fn load_multilingual_v2(
        pack_dir: String,
        mkl_runtime_dir: String,
        style: String,
        language_hint: Option<String>,
    ) -> Result<Arc<Self>, V4BindingError> {
        #[cfg(all(
            feature = "v4-mkl",
            target_os = "linux",
            target_arch = "x86_64",
            target_env = "gnu"
        ))]
        {
            let style = style.parse().map_err(invalid_argument)?;
            let hint = match language_hint {
                Some(hint) => hint.parse().map_err(invalid_argument)?,
                None => LanguageHint::default(),
            };
            let engine =
                MultilingualV2Engine::load(Path::new(&pack_dir), Path::new(&mkl_runtime_dir))?;
            Ok(Arc::new(Self {
                inner: FileEngine::MultilingualV2 { engine, hint },
                style,
            }))
        }
        #[cfg(not(all(
            feature = "v4-mkl",
            target_os = "linux",
            target_arch = "x86_64",
            target_env = "gnu"
        )))]
        {
            let _ = (pack_dir, mkl_runtime_dir, style, language_hint);
            Err(V4BindingError::UnsupportedCapability)
        }
    }

    /// Recognize a supported container of at most 30 seconds, synchronously.
    pub fn transcribe_file(&self, path: String) -> Result<V4Transcript, V4BindingError> {
        #[cfg(all(
            feature = "v4-mkl",
            target_os = "linux",
            target_arch = "x86_64",
            target_env = "gnu"
        ))]
        {
            let path = Path::new(&path);
            let transcript = match &self.inner {
                FileEngine::Rnnt(engine) => engine.transcribe_file(path, self.style, None),
                FileEngine::MultilingualV2 { engine, hint } => {
                    engine.transcribe_file(path, self.style, *hint, None)
                }
                FileEngine::Ctc(engine) => {
                    let result = engine.transcribe_file(path, self.style, None)?;
                    return file_transcript(
                        result.style,
                        result.text,
                        result.words,
                        result.tokens,
                        result.duration_s,
                        result.confidence,
                    );
                }
            }?;
            file_transcript(
                transcript.style,
                transcript.text,
                transcript.words,
                transcript.tokens,
                transcript.duration_s,
                transcript.confidence,
            )
        }
        #[cfg(not(all(
            feature = "v4-mkl",
            target_os = "linux",
            target_arch = "x86_64",
            target_env = "gnu"
        )))]
        {
            let _ = path;
            Err(V4BindingError::UnsupportedCapability)
        }
    }
}

#[cfg(all(
    feature = "v4-mkl",
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
))]
fn invalid_argument(error: impl Display) -> V4BindingError {
    V4BindingError::InvalidArgument {
        msg: error.to_string(),
    }
}

#[cfg(all(
    feature = "v4-mkl",
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
))]
fn file_transcript(
    style: TranscriptStyle,
    text: String,
    words: Vec<WordInfo>,
    tokens: Vec<CoreV4Token>,
    duration_s: f64,
    confidence: Option<f32>,
) -> Result<V4Transcript, V4BindingError> {
    let tokens = tokens
        .into_iter()
        .map(|token| -> Result<V4Token, V4BindingError> {
            let error =
                |e: std::num::TryFromIntError| V4BindingError::Inference { msg: e.to_string() };
            Ok(V4Token {
                id: u32::try_from(token.id).map_err(error)?,
                frame: u32::try_from(token.frame).map_err(error)?,
                confidence: token.confidence,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(V4Transcript {
        style: style.as_str().to_owned(),
        text,
        words: words.into_iter().map(word_from).collect(),
        tokens,
        duration_s,
        confidence,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_v4_capability_and_explicit_errors() {
        let result = V4Engine::new("unused".into(), "unused".into(), "auto".into());
        if v4_supported() {
            assert!(matches!(
                result,
                Err(V4BindingError::InvalidArgument { .. })
            ));
        } else {
            assert!(matches!(result, Err(V4BindingError::UnsupportedCapability)));
        }
    }

    #[cfg(all(
        feature = "v4-mkl",
        target_os = "linux",
        target_arch = "x86_64",
        target_env = "gnu"
    ))]
    #[test]
    fn test_v4_missing_pack_is_not_a_v3_fallback() {
        let dir = tempfile::tempdir().unwrap();
        let result = V4Engine::new(
            dir.path().display().to_string(),
            dir.path().display().to_string(),
            "raw".into(),
        );
        assert!(matches!(result, Err(V4BindingError::ModelNotFound { .. })));
    }
}
