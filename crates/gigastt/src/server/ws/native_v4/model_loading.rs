//! Model loading for verified streaming profiles.

use super::*;
use std::path::Path;

impl NativeV4Streaming {
    /// Verify and load the exact cached streaming pack. No download or fallback.
    pub fn load(
        pack: &Path,
        runtime: &Path,
        default_context: V4StreamContext,
    ) -> Result<Self, GigasttError> {
        Self::load_with_runtime(pack, Some(runtime), default_context)
    }
    /// Load the distinct qualified v4 CTC streaming graph group.
    pub fn load_ctc(
        pack: &Path,
        runtime: &Path,
        default_context: V4StreamContext,
    ) -> Result<Self, GigasttError> {
        Self::load_ctc_with_runtime(pack, Some(runtime), default_context)
    }
    /// Recognition architecture of this loaded native streaming profile.
    pub fn head(&self) -> PackHead {
        self.engine.head()
    }
    /// Explicitly load a conditioned native streaming pack, never a v4 or file fallback.
    pub fn load_multilingual(
        pack: &Path,
        runtime: &Path,
        default_context: V4StreamContext,
        hint: LanguageHint,
    ) -> Result<Self, GigasttError> {
        Ok(Self {
            engine: NativeEngine::Multilingual(MultilingualV2StreamingEngine::load(pack, runtime)?),
            default_context,
            default_hint: Some(hint),
        })
    }
    /// Load a previously verified same-family streaming descriptor; consumed graph bytes are rehashed.
    pub fn from_multilingual_pack(
        pack: &gigastt_core::model::QualifiedMultilingualStreamingPack,
        runtime: &Path,
        default_context: V4StreamContext,
        hint: LanguageHint,
    ) -> Result<Self, GigasttError> {
        Self::from_multilingual_pack_with_runtime(pack, Some(runtime), default_context, hint)
    }
    pub(crate) fn family(&self) -> &'static str {
        protocol::family(self.default_hint)
    }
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
