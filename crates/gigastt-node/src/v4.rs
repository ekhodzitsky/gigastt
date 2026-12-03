//! Separate optional full-context v4 binding; no legacy Stream compatibility.

use crate::Word;
use napi::bindgen_prelude::*;
use napi_derive::napi;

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
    std::{fmt::Display, path::Path, sync::Arc},
};

/// Whether this addon was built with the qualified optional v4 backend.
#[napi]
pub fn v4_supported() -> bool {
    cfg!(all(
        feature = "v4-mkl",
        target_os = "linux",
        target_arch = "x86_64",
        target_env = "gnu"
    ))
}

#[cfg(not(all(
    feature = "v4-mkl",
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
)))]
fn unsupported() -> Error {
    Error::new(
        Status::GenericFailure,
        "UnsupportedCapability: v4 requires a Linux x86-64 GNU addon built with v4-mkl".to_owned(),
    )
}

#[cfg(all(
    feature = "v4-mkl",
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
))]
fn v4_error(error: gigastt_core::error::GigasttError) -> Error {
    use gigastt_core::error::GigasttError;
    let prefix = match &error {
        GigasttError::ModelLoad { .. } => "ModelNotFound",
        GigasttError::InvalidInput { .. } => "InvalidArgument",
        GigasttError::InvalidAudio { .. } => "InvalidAudio",
        GigasttError::AudioTooLong { .. } => "AudioTooLong",
        GigasttError::Cancelled => "Cancelled",
        _ => "Inference",
    };
    let detail = if matches!(&error, GigasttError::ModelLoad { .. }) {
        format!("{error}; check the exact versioned v4 pack and trusted local MKL runtime")
    } else {
        error.to_string()
    };
    Error::new(Status::GenericFailure, format!("{prefix}: {detail}"))
}

/// Exact emitted v4 token metadata. Confidence is a model score, not calibration.
#[napi(object)]
pub struct V4Token {
    pub id: u32,
    pub frame: u32,
    pub confidence: f64,
}

/// Full-context v4 result, with literal decoded text separate from word groups.
#[napi(object)]
pub struct V4Transcript {
    pub style: String,
    pub text: String,
    pub words: Vec<Word>,
    pub tokens: Vec<V4Token>,
    pub duration_s: f64,
    pub confidence: Option<f64>,
}

#[cfg(all(
    feature = "v4-mkl",
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
))]
#[derive(Clone)]
enum FileEngine {
    Rnnt(Arc<CoreV4Engine>),
    Ctc(Arc<V4CtcEngine>),
    MultilingualV2 {
        engine: Arc<MultilingualV2Engine>,
        hint: LanguageHint,
    },
}

/// Explicit local GigaAM FP32 CPU file engine.
#[napi]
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

#[napi]
impl V4Engine {
    /// Load the bilingual RNNT pack with the explicit trusted local MKL runtime.
    #[napi(constructor)]
    pub fn new(pack_dir: String, mkl_runtime_dir: String, style: String) -> Result<Self> {
        #[cfg(all(
            feature = "v4-mkl",
            target_os = "linux",
            target_arch = "x86_64",
            target_env = "gnu"
        ))]
        {
            let style = style.parse().map_err(invalid_argument)?;
            let inner = CoreV4Engine::load(Path::new(&pack_dir), Path::new(&mkl_runtime_dir))
                .map_err(v4_error)?;
            Ok(Self {
                inner: FileEngine::Rnnt(Arc::new(inner)),
                style,
            })
        }
        #[cfg(not(all(
            feature = "v4-mkl",
            target_os = "linux",
            target_arch = "x86_64",
            target_env = "gnu"
        )))]
        {
            let _ = (pack_dir, mkl_runtime_dir, style);
            Err(unsupported())
        }
    }

    /// Load the bilingual CTC pack with the explicit trusted local MKL runtime.
    #[napi(factory, js_name = "loadCtc")]
    pub fn load_ctc(pack_dir: String, mkl_runtime_dir: String, style: String) -> Result<Self> {
        #[cfg(all(
            feature = "v4-mkl",
            target_os = "linux",
            target_arch = "x86_64",
            target_env = "gnu"
        ))]
        {
            let style = style.parse().map_err(invalid_argument)?;
            let engine = V4CtcEngine::load(Path::new(&pack_dir), Path::new(&mkl_runtime_dir))
                .map_err(v4_error)?;
            Ok(Self {
                inner: FileEngine::Ctc(Arc::new(engine)),
                style,
            })
        }
        #[cfg(not(all(
            feature = "v4-mkl",
            target_os = "linux",
            target_arch = "x86_64",
            target_env = "gnu"
        )))]
        {
            let _ = (pack_dir, mkl_runtime_dir, style);
            Err(unsupported())
        }
    }

    /// Load the Multilingual-v2 RNNT pack with a fixed language hint.
    #[napi(factory, js_name = "loadMultilingualV2")]
    pub fn load_multilingual_v2(
        pack_dir: String,
        mkl_runtime_dir: String,
        style: String,
        language_hint: Option<String>,
    ) -> Result<Self> {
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
                MultilingualV2Engine::load(Path::new(&pack_dir), Path::new(&mkl_runtime_dir))
                    .map_err(v4_error)?;
            Ok(Self {
                inner: FileEngine::MultilingualV2 {
                    engine: Arc::new(engine),
                    hint,
                },
                style,
            })
        }
        #[cfg(not(all(
            feature = "v4-mkl",
            target_os = "linux",
            target_arch = "x86_64",
            target_env = "gnu"
        )))]
        {
            let _ = (pack_dir, mkl_runtime_dir, style, language_hint);
            Err(unsupported())
        }
    }

    /// Recognize a supported container of at most 30 seconds. The native
    /// engine serializes requests; inference runs off the JS event loop.
    #[napi(ts_return_type = "Promise<V4Transcript>")]
    pub fn transcribe_file(&self, path: String) -> AsyncTask<V4TranscribeFileTask> {
        #[cfg(not(all(
            feature = "v4-mkl",
            target_os = "linux",
            target_arch = "x86_64",
            target_env = "gnu"
        )))]
        let _ = path;
        AsyncTask::new(V4TranscribeFileTask {
            #[cfg(all(
                feature = "v4-mkl",
                target_os = "linux",
                target_arch = "x86_64",
                target_env = "gnu"
            ))]
            engine: self.inner.clone(),
            #[cfg(all(
                feature = "v4-mkl",
                target_os = "linux",
                target_arch = "x86_64",
                target_env = "gnu"
            ))]
            style: self.style,
            #[cfg(all(
                feature = "v4-mkl",
                target_os = "linux",
                target_arch = "x86_64",
                target_env = "gnu"
            ))]
            path,
        })
    }
}

pub struct V4TranscribeFileTask {
    #[cfg(all(
        feature = "v4-mkl",
        target_os = "linux",
        target_arch = "x86_64",
        target_env = "gnu"
    ))]
    engine: FileEngine,
    #[cfg(all(
        feature = "v4-mkl",
        target_os = "linux",
        target_arch = "x86_64",
        target_env = "gnu"
    ))]
    style: TranscriptStyle,
    #[cfg(all(
        feature = "v4-mkl",
        target_os = "linux",
        target_arch = "x86_64",
        target_env = "gnu"
    ))]
    path: String,
}

#[napi]
impl Task for V4TranscribeFileTask {
    type Output = V4Transcript;
    type JsValue = V4Transcript;

    fn compute(&mut self) -> Result<Self::Output> {
        #[cfg(all(
            feature = "v4-mkl",
            target_os = "linux",
            target_arch = "x86_64",
            target_env = "gnu"
        ))]
        {
            let path = Path::new(&self.path);
            let transcript = match &self.engine {
                FileEngine::Rnnt(engine) => engine.transcribe_file(path, self.style, None),
                FileEngine::MultilingualV2 { engine, hint } => {
                    engine.transcribe_file(path, self.style, *hint, None)
                }
                FileEngine::Ctc(engine) => {
                    let result = engine
                        .transcribe_file(path, self.style, None)
                        .map_err(v4_error)?;
                    return file_transcript(
                        result.style,
                        result.text,
                        result.words,
                        result.tokens,
                        result.duration_s,
                        result.confidence,
                    );
                }
            }
            .map_err(v4_error)?;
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
            Err(unsupported())
        }
    }

    fn resolve(&mut self, _env: Env, output: Self::Output) -> Result<Self::JsValue> {
        Ok(output)
    }
}

#[cfg(all(
    feature = "v4-mkl",
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
))]
fn invalid_argument(error: impl Display) -> Error {
    Error::new(Status::InvalidArg, format!("InvalidArgument: {error}"))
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
) -> Result<V4Transcript> {
    let tokens = tokens
        .into_iter()
        .map(|token| -> Result<V4Token> {
            Ok(V4Token {
                id: u32::try_from(token.id).map_err(crate::inference_err)?,
                frame: u32::try_from(token.frame).map_err(crate::inference_err)?,
                confidence: token.confidence,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(V4Transcript {
        style: style.as_str().to_owned(),
        text,
        words: words.into_iter().map(word_from).collect(),
        tokens,
        duration_s,
        confidence: confidence.map(f64::from),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_v4_capability_and_explicit_errors() {
        let error = V4Engine::new("unused".into(), "unused".into(), "auto".into())
            .err()
            .expect("unsupported or invalid style must fail before model loading");
        assert!(error.reason.starts_with(if v4_supported() {
            "InvalidArgument:"
        } else {
            "UnsupportedCapability:"
        }));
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
        let error = V4Engine::new(
            dir.path().display().to_string(),
            dir.path().display().to_string(),
            "raw".into(),
        )
        .err()
        .expect("missing versioned pack");
        assert!(error.reason.starts_with("ModelNotFound:"));
    }
}
