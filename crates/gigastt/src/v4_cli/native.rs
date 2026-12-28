//! Native v4 model loading and command execution for supported v4 targets.
use super::{ServerModels, V4Selection};
use anyhow::{Result, ensure};
use gigastt::{
    batch::TranscribeFn,
    server::{self, NativeV4Streaming, ServerConfig},
};
use gigastt_core::{
    export::ExportFormat,
    inference::v4::{GigaamVad, LanguageHint, MultilingualV2Engine, V4CtcEngine, V4Engine},
    model::{
        PackHead, QualifiedMultilingualStreamingPack, QualifiedMultilingualV2Pack, V4StreamContext,
    },
};
use std::{
    path::{Path, PathBuf},
    str::FromStr,
    sync::Arc,
};

pub(crate) async fn transcribe(selection: V4Selection, args: crate::TranscribeArgs) -> Result<()> {
    let format = ExportFormat::from_str(&args.format).map_err(|e| anyhow::anyhow!("{e}"))?;
    let result = tokio::task::spawn_blocking(move || {
        let run = load_transcriber(
            selection,
            Path::new(&args.model.model_dir),
            args.v4_gigaam_vad_model.as_deref(),
        )?;
        run(args.file.into())
    })
    .await??;
    let options = crate::transcribe_cmd::render_opts(
        args.max_chars_per_line,
        args.max_words_per_line,
        args.word_timestamps,
    );
    let rendered = format.render(&result, &options);
    if let Some(path) = args.output {
        std::fs::write(path, rendered)?;
    } else {
        println!("{rendered}");
    }
    Ok(())
}

/// Load one qualified full-context engine for serial offline directory transcription.
pub(crate) async fn batch_transcribe_fn(
    selection: V4Selection,
    model_dir: String,
    gigaam_vad_model: Option<PathBuf>,
) -> Result<TranscribeFn> {
    tokio::task::spawn_blocking(move || {
        load_transcriber(
            selection,
            Path::new(&model_dir),
            gigaam_vad_model.as_deref(),
        )
    })
    .await?
}

fn load_transcriber(
    selection: V4Selection,
    pack: &Path,
    vad_path: Option<&Path>,
) -> Result<TranscribeFn> {
    let style = selection.style;
    if let Some(vad_path) = vad_path {
        ensure!(
            selection.supports_gigaam_vad(),
            "GigaAM VAD requires explicit raw v4 RNNT"
        );
        let vad = GigaamVad::load_with_runtime(vad_path, selection.mkl_dir.as_deref())?;
        let engine = V4Engine::load_with_runtime(pack, selection.mkl_dir.as_deref())?;
        return Ok(Arc::new(move |path| {
            Ok(engine
                .transcribe_file_with_gigaam_vad(&path, style, &vad, None)?
                .transcript)
        }));
    }
    if let Some(hint) = selection.multilingual_hint {
        let engine = MultilingualV2Engine::load_with_runtime(pack, selection.mkl_dir.as_deref())?;
        return Ok(Arc::new(move |path| {
            Ok(server::v4_result(
                engine.transcribe_file(&path, style, hint, None)?,
            ))
        }));
    }
    load_single_head(selection, pack)
}

fn load_single_head(selection: V4Selection, pack: &Path) -> Result<TranscribeFn> {
    let style = selection.style;
    match selection.head {
        PackHead::Rnnt => {
            let engine = V4Engine::load_with_runtime(pack, selection.mkl_dir.as_deref())?;
            Ok(Arc::new(move |path| {
                Ok(server::v4_result(
                    engine.transcribe_file(&path, style, None)?,
                ))
            }))
        }
        PackHead::Ctc => {
            let engine = V4CtcEngine::load_with_runtime(pack, selection.mkl_dir.as_deref())?;
            Ok(Arc::new(move |path| {
                Ok(server::v4_ctc_result(
                    engine.transcribe_file(&path, style, None)?,
                ))
            }))
        }
        _ => anyhow::bail!("unsupported v4 head"),
    }
}

pub(crate) async fn serve(
    selection: V4Selection,
    models: ServerModels,
    config: ServerConfig,
) -> Result<()> {
    ensure!(
        models.file_vad_model.is_none() || selection.supports_gigaam_vad(),
        "--v4-file-vad-model requires explicit raw GigaAM v4 RNNT FP32"
    );
    let style = selection.style;
    if let Some(hint) = selection.multilingual_hint {
        let (engine, streaming) = tokio::task::spawn_blocking(move || {
            models.load_multilingual(selection.mkl_dir.as_deref(), hint)
        })
        .await??;
        server::run_multilingual_v2_files_with_streaming(
            engine, style, hint, config, streaming, None,
        )
        .await
    } else if selection.head == PackHead::Ctc {
        let (engine, streaming) =
            tokio::task::spawn_blocking(move || models.load_ctc(selection.mkl_dir.as_deref()))
                .await??;
        server::run_v4_ctc_files_with_streaming(engine, style, config, streaming, None).await
    } else {
        ensure!(selection.head == PackHead::Rnnt, "unsupported v4 head");
        let (engine, streaming, vad) =
            tokio::task::spawn_blocking(move || models.load_rnnt(selection.mkl_dir.as_deref()))
                .await??;
        if let Some(vad) = vad {
            server::run_v4_files_with_gigaam_vad(engine, vad, config, streaming, None).await
        } else {
            server::run_v4_files_with_streaming(engine, style, config, streaming, None).await
        }
    }
}

impl ServerModels {
    fn load_multilingual(
        &self,
        mkl: Option<&Path>,
        hint: LanguageHint,
    ) -> Result<(MultilingualV2Engine, Option<NativeV4Streaming>)> {
        let context = V4StreamContext::from_millis(self.future_context_ms)?;
        let model = Path::new(&self.model_dir);
        let Some(dir) = self.streaming_dir.as_deref() else {
            return Ok((MultilingualV2Engine::load_with_runtime(model, mkl)?, None));
        };
        // Validate both separately typed packs before constructing either model.
        let pack = QualifiedMultilingualStreamingPack::load(dir)?;
        let file_pack = QualifiedMultilingualV2Pack::load(model)?;
        let streaming =
            NativeV4Streaming::from_multilingual_pack_with_runtime(&pack, mkl, context, hint)?;
        let engine = MultilingualV2Engine::from_pack_with_runtime(&file_pack, mkl)?;
        Ok((engine, Some(streaming)))
    }

    fn load_ctc(&self, mkl: Option<&Path>) -> Result<(V4CtcEngine, Option<NativeV4Streaming>)> {
        let context = V4StreamContext::from_millis(self.future_context_ms)?;
        let engine = V4CtcEngine::load_with_runtime(Path::new(&self.model_dir), mkl)?;
        let streaming = self
            .streaming_dir
            .as_deref()
            .map(|dir| NativeV4Streaming::load_ctc_with_runtime(dir, mkl, context))
            .transpose()?;
        Ok((engine, streaming))
    }

    fn load_rnnt(
        &self,
        mkl: Option<&Path>,
    ) -> Result<(V4Engine, Option<NativeV4Streaming>, Option<GigaamVad>)> {
        let context = V4StreamContext::from_millis(self.future_context_ms)?;
        let vad = self
            .file_vad_model
            .as_deref()
            .map(|path| GigaamVad::load_with_runtime(path, mkl))
            .transpose()?;
        let engine = V4Engine::load_with_runtime(Path::new(&self.model_dir), mkl)?;
        let streaming = self
            .streaming_dir
            .as_deref()
            .map(|dir| NativeV4Streaming::load_with_runtime(dir, mkl, context))
            .transpose()?;
        Ok((engine, streaming, vad))
    }
}
