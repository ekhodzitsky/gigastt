//! Offline file engines for transcribe, batch and watch.
use super::V4Selection;
use crate::v4_file::{v4_ctc_result, v4_result};
use anyhow::{Result, ensure};
use gigastt::batch::TranscribeFn;
use gigastt_core::inference::v4::{GigaamVad, MultilingualV2Engine, V4CtcEngine, V4Engine};
use gigastt_core::model::PackHead;
use std::{path::PathBuf, sync::Arc};

pub(super) fn load_transcriber(
    selection: V4Selection,
    model_dir: String,
    vad_path: Option<PathBuf>,
) -> Result<TranscribeFn> {
    let pack = model_dir.as_ref();
    let style = selection.style;
    let mkl = selection.mkl_dir.as_deref();
    if let Some(vad_path) = vad_path.as_deref() {
        ensure!(
            selection.supports_gigaam_vad(),
            "GigaAM VAD requires explicit raw v4 RNNT"
        );
        let vad = GigaamVad::load_with_runtime(vad_path, mkl)?;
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
