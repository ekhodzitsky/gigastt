//! Offline file engines for transcribe, batch and watch.
use super::V4Selection;
use crate::v4_file::{v4_ctc_result, v4_result};
use anyhow::{Result, ensure};
use gigastt::batch::TranscribeFn;
use gigastt_core::inference::TranscribeResult;
use gigastt_core::inference::v4::{GigaamVad, MultilingualV2Engine, V4CtcEngine, V4Engine};
use gigastt_core::model::PackHead;
use std::{path::PathBuf, sync::Arc};

pub(crate) async fn transcribe(
    selection: V4Selection,
    args: crate::TranscribeArgs,
) -> Result<TranscribeResult> {
    tokio::task::spawn_blocking(move || {
        let run = load_transcriber(selection, args.model.model_dir, args.v4_gigaam_vad_model)?;
        run(args.file.into())
    })
    .await?
}

/// Load one qualified full-context engine for serial offline directory transcription.
pub(crate) async fn batch_transcribe_fn(
    selection: V4Selection,
    model_dir: String,
    gigaam_vad_model: Option<PathBuf>,
) -> Result<TranscribeFn> {
    tokio::task::spawn_blocking(move || load_transcriber(selection, model_dir, gigaam_vad_model))
        .await?
}

fn load_transcriber(
    selection: V4Selection,
    model_dir: String,
    vad_path: Option<PathBuf>,
) -> Result<TranscribeFn> {
    let pack = model_dir.as_ref();
    let style = selection.style;
    let mkl = selection.mkl_dir.as_deref();
    if let Some(vad_path) = vad_path {
        ensure!(
            selection.supports_gigaam_vad(),
            "GigaAM VAD requires explicit raw v4 RNNT"
        );
        let vad = GigaamVad::load_with_runtime(&vad_path, mkl)?;
        let engine = V4Engine::load_with_runtime(pack, mkl)?;
        return Ok(Arc::new(move |path| {
            Ok(engine
                .transcribe_file_with_gigaam_vad(&path, style, &vad, None)?
                .transcript)
        }));
    }
    let run: TranscribeFn = match (selection.multilingual_hint, selection.head) {
        (Some(hint), _) => {
            let engine = MultilingualV2Engine::load_with_runtime(pack, mkl)?;
            Arc::new(move |path| Ok(v4_result(engine.transcribe_file(&path, style, hint, None)?)))
        }
        (_, PackHead::Rnnt) => {
            let engine = V4Engine::load_with_runtime(pack, mkl)?;
            Arc::new(move |path| Ok(v4_result(engine.transcribe_file(&path, style, None)?)))
        }
        (_, PackHead::Ctc) => {
            let engine = V4CtcEngine::load_with_runtime(pack, mkl)?;
            Arc::new(move |path| Ok(v4_ctc_result(engine.transcribe_file(&path, style, None)?)))
        }
        _ => anyhow::bail!("unsupported v4 head"),
    };
    Ok(run)
}
