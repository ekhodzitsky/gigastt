//! CLI entry points for platforms without native v4 inference.
use super::{ServerModels, V4Selection};
use anyhow::{Result, bail};
use std::path::PathBuf;

const MISSING_RUNTIME: &str =
    "v4 requires a GNU Linux x86-64 build with --features v4-mkl or --features v4-portable";

pub(crate) async fn transcribe(
    _selection: V4Selection,
    _args: crate::TranscribeArgs,
) -> Result<gigastt_core::inference::TranscribeResult> {
    bail!(MISSING_RUNTIME)
}

pub(crate) async fn batch_transcribe_fn(
    _selection: V4Selection,
    _model_dir: String,
    _gigaam_vad_model: Option<PathBuf>,
) -> Result<gigastt::batch::TranscribeFn> {
    bail!(MISSING_RUNTIME)
}

pub(crate) async fn serve(
    selection: V4Selection,
    models: ServerModels,
    _config: gigastt::server::ServerConfig,
) -> Result<()> {
    let _ = (
        selection.mkl_dir,
        models.model_dir,
        models.file_vad_model,
        models.streaming_dir,
        models.future_context_ms,
    );
    bail!(MISSING_RUNTIME)
}
