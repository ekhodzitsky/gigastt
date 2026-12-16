//! Model loading for verified streaming profiles.

use super::*;

impl NativeV4Streaming {
    /// Use the portable FFT when no explicit MKL directory is provided.
    pub fn load_with_runtime(
        pack: &Path,
        runtime: Option<&Path>,
        default_context: V4StreamContext,
    ) -> Result<Self, GigasttError> {
        Ok(Self {
            engine: NativeEngine::V4(Arc::new(V4StreamingEngine::load_with_runtime(
                pack, runtime,
            )?)),
            default_context,
            default_hint: None,
        })
    }
    /// Use the portable FFT when no explicit MKL directory is provided.
    pub fn load_ctc_with_runtime(
        pack: &Path,
        runtime: Option<&Path>,
        default_context: V4StreamContext,
    ) -> Result<Self, GigasttError> {
        Ok(Self {
            engine: NativeEngine::V4(Arc::new(V4StreamingEngine::load_ctc_with_runtime(
                pack, runtime,
            )?)),
            default_context,
            default_hint: None,
        })
    }
    /// Use the portable FFT when no explicit MKL directory is provided.
    pub fn from_multilingual_pack_with_runtime(
        pack: &gigastt_core::model::QualifiedMultilingualStreamingPack,
        runtime: Option<&Path>,
        default_context: V4StreamContext,
        hint: LanguageHint,
    ) -> Result<Self, GigasttError> {
        Ok(Self {
            engine: NativeEngine::Multilingual(
                MultilingualV2StreamingEngine::from_pack_with_runtime(pack, runtime)?,
            ),
            default_context,
            default_hint: Some(hint),
        })
    }
}
