//! Model download and management.
//!
//! Downloads GigaAM v3 ONNX files to `~/.gigastt/models/`.
//! Default `rnnt` / `e2e_rnnt` INT8 comes from GitHub Releases; `ml_ctc` /
//! `ml_ctc_large` and optional sidecars come from HuggingFace.
//! Recognition heads are selectable via [`ModelVariant`]: the plain `rnnt`
//! head (default — lower WER, bare lowercase output) and the `e2e_rnnt` head
//! (punctuation / casing / ITN baked in), plus the multilingual CTC heads.
//!
//! An optional `manifest.toml` in the model directory can override ONNX/vocab
//! basenames and select the architecture for third-party packs (see
//! [`ModelManifest`]). When absent, load paths use the hardcoded
//! [`ModelVariant`] filenames.

mod cache;
mod download;
#[cfg(v4_ort)]
mod gigaam_vad;
#[cfg(v4_ort)]
pub(crate) use gigaam_vad::VerifiedGigaamVadGraph;
mod manifest;
mod progress;
mod variant;
mod versioned;

#[cfg(feature = "coreml")]
pub(crate) use cache::coreml_cache_dir;
pub use cache::{
    CoremlCachePruneReport, DedupeReport, OptimizedCachePruneReport, dedupe_model_dir,
    optimized_cache_basename, prune_coreml_cache, prune_optimized_cache, prune_optimized_cache_dir,
};
pub(crate) use cache::{optimized_content_basename, optimized_source_hash};
pub(crate) use manifest::ConfiguredManifest;
pub use manifest::{
    MANIFEST_FILE, ManifestFiles, ModelManifest, ModelPrecision, ResolvedEncoder,
    reject_versioned_pack,
};
pub use versioned::{
    ArtifactRole, CtcArtifactRole, CtcPackAbi, CtcPackDescriptor, CtcStreamingArtifactRole,
    CtcStreamingPackDescriptor, MULTILINGUAL_STREAMING_FRONT_CACHE_SHAPES,
    MULTILINGUAL_STREAMING_LAYER_CACHE_SHAPES, MultilingualStreamingPackDescriptor,
    MultilingualV2PackDescriptor, PackAbi, PackArtifact, PackFamily, PackHead, PackMode,
    PackProvenance, PackSelection, QualifiedMultilingualStreamingPack, QualifiedMultilingualV2Pack,
    QualifiedV4CtcPack, QualifiedV4CtcStreamingPack, QualifiedV4Pack, QualifiedV4StreamingPack,
    SplitAbi, StreamingArtifactRole, StreamingPackAbi, StreamingPackDescriptor,
    StreamingTensorSpec, TensorAxis, TensorElement, TensorSpec, TranscriptStyle, V4_RNNT_SPLIT_ABI,
    V4_STREAMING_CONTEXTS_MS, V4_STREAMING_FRAME_SHIFT_SECONDS, V4_STREAMING_FRONT_CACHE_SHAPES,
    V4_STREAMING_LAYER_CACHE_SHAPES, V4_STREAMING_LEFT_CONTEXT_FRAMES, V4HeadFiles,
    V4StreamContext, VersionedPackDescriptor, ctc_classes, multilingual_streaming_graph_specs,
    multilingual_v2_abi,
};
#[cfg(v4_ort)]
pub(crate) use versioned::{
    VerifiedMultilingualStreamingGraph, VerifiedMultilingualV2Graph, VerifiedV4CtcGraph,
    VerifiedV4CtcStreamingGraph, VerifiedV4Graph, VerifiedV4StreamingGraph,
};

#[cfg(all(feature = "net", feature = "ane"))]
pub use download::ensure_ane_packages;
#[cfg(all(feature = "net", feature = "diarization-runtime"))]
pub use download::ensure_speaker_model;
pub(crate) use download::verify_pinned_checksum;
pub use download::{
    VariantAction, default_model_dir, default_punct_model_dir, default_vad_model_dir,
    is_model_present, is_prequantized_present, is_usable_present, resolve_variant,
};
#[cfg(feature = "ane")]
pub use download::{
    ane_package_complete, ane_package_dir_name, default_ane_model_dir, is_ane_present,
};
#[cfg(feature = "net")]
pub use download::{
    ensure_fp32_model_variant, ensure_model, ensure_model_variant,
    ensure_prequantized_model_variant, ensure_punct_model, ensure_vad_model,
};

#[cfg(feature = "net")]
pub use download::fetch::{enable_offline_mode, offline_mode};

#[cfg(feature = "net")]
pub use progress::classify_download_error;
pub use progress::{
    ProgressErrorKind, ProgressEvent, ProgressMode, emit_progress_event, progress_mode,
    set_progress_mode,
};

#[cfg(feature = "ane")]
pub use variant::ANE_BUCKETS;
pub use variant::ModelVariant;
#[cfg(feature = "diarization-runtime")]
pub use variant::SPEAKER_MODEL_FILE;
#[cfg(speaker_coreml)]
pub(crate) use variant::SPEAKER_MODEL_SHA256;

/// Count the bytes actually read as well as hashing them. Callers that
/// validate pinned sizes pass a reader bounded to the expected size plus one.
fn hash_reader(mut reader: impl std::io::Read) -> std::io::Result<(u64, String)> {
    let mut hash = crate::sha256::Sha256::new();
    let mut buf = [0; 64 * 1024];
    let mut bytes = 0;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            return Ok((bytes, crate::sha256::hex_lower(&hash.finalize())));
        }
        bytes += n as u64;
        hash.update(&buf[..n]);
    }
}

#[cfg(test)]
mod tests;
