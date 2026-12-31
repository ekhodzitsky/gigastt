//! Explicit family selection, isolated from the legacy model variant recipe.
use anyhow::{Context, Result, ensure};
use clap::Args;
use gigastt_core::{inference::v4::LanguageHint, model::TranscriptStyle};
use std::path::PathBuf;

mod validation;
#[cfg(test)]
use validation::validate_command;
pub(crate) use validation::validate_requested_profile;

#[cfg(v4_inference)]
mod file;
#[cfg(v4_inference)]
mod native;
#[cfg(v4_inference)]
pub(crate) use file::{batch_transcribe_fn, transcribe};
#[cfg(v4_inference)]
pub(crate) use native::serve;

#[cfg(not(v4_inference))]
mod unsupported;
#[cfg(not(v4_inference))]
pub(crate) use unsupported::{batch_transcribe_fn, serve, transcribe};

#[cfg(test)]
mod tests;

/// Model inputs shared by the v4 server's file and optional streaming engines.
pub(crate) struct ServerModels {
    pub model_dir: String,
    pub file_vad_model: Option<PathBuf>,
    pub streaming_dir: Option<PathBuf>,
    pub future_context_ms: u16,
}

#[derive(Args, Default)]
pub(crate) struct FamilyArgs {
    /// Explicit family: gigaam_v3 (default), gigaam_v4, or gigaam_multilingual_v2.
    #[arg(long, global=true, env="GIGASTT_MODEL_FAMILY", value_parser=["gigaam_v3","gigaam_v4","gigaam_multilingual_v2"])]
    model_family: Option<String>,
    /// Choose rnnt or ctc for GigaAM v4. Multilingual-v2 uses rnnt automatically.
    #[arg(long, global=true, env="GIGASTT_MODEL_HEAD", value_parser=["rnnt","ctc"])]
    model_head: Option<String>,
    /// Explicit v4 transcript style (raw or e2e).
    #[arg(long, global=true, env="GIGASTT_TRANSCRIPT_STYLE", value_parser=["raw","e2e"])]
    transcript_style: Option<String>,
    /// Optional for GigaAM v4 and Multilingual-v2. Only fp32 is supported.
    #[arg(long, global=true, env="GIGASTT_MODEL_PRECISION", value_parser=["fp32"])]
    model_precision: Option<String>,
    /// Multilingual-v2 conditioning hint: auto or hyphen-separated language tags.
    #[arg(
        long,
        global = true,
        env = "GIGASTT_LANGUAGE_HINT",
        value_name = "TAGS"
    )]
    language_hint: Option<LanguageHint>,
    /// Verified MKL directory. Omit only with v4-portable to select the Rust FFT.
    #[arg(
        long,
        global = true,
        env = "GIGASTT_V4_MKL_RUNTIME_DIR",
        value_name = "PATH"
    )]
    v4_mkl_runtime_dir: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Model {
    Rnnt,
    Ctc,
    Multilingual(LanguageHint),
}

impl Model {
    fn select(
        family: Option<&str>,
        head: Option<&str>,
        hint: Option<LanguageHint>,
    ) -> Option<Self> {
        match (family?, head) {
            ("gigaam_v4", Some("rnnt")) => Some(Self::Rnnt),
            ("gigaam_v4", Some("ctc")) => Some(Self::Ctc),
            ("gigaam_multilingual_v2", None | Some("rnnt")) => {
                Some(Self::Multilingual(hint.unwrap_or_default()))
            }
            _ => None,
        }
    }
}

pub(crate) struct V4Selection {
    model: Model,
    style: TranscriptStyle,
    mkl_dir: Option<PathBuf>,
}

impl V4Selection {
    fn supports_gigaam_vad(&self) -> bool {
        self.style == TranscriptStyle::Raw && self.model == Model::Rnnt
    }
}

impl FamilyArgs {
    pub(crate) fn resolve(&self) -> Result<Option<V4Selection>> {
        let family = self.model_family.as_deref();
        ensure!(
            family == Some("gigaam_multilingual_v2") || self.language_hint.is_none(),
            "--language-hint requires --model-family gigaam_multilingual_v2"
        );
        if !matches!(family, Some("gigaam_v4" | "gigaam_multilingual_v2")) {
            ensure!(
                self.model_head.is_none()
                    && self.transcript_style.is_none()
                    && self.model_precision.is_none()
                    && self.v4_mkl_runtime_dir.is_none(),
                "v4 model head/style/precision/runtime options require --model-family gigaam_v4"
            );
            return Ok(None);
        }
        let model = Model::select(family, self.model_head.as_deref(), self.language_hint).context(
            "v4 requires explicit --model-head rnnt or ctc; Multilingual-v2 requires rnnt",
        )?;
        let style = self
            .transcript_style
            .as_deref()
            .and_then(|s| s.parse().ok())
            .context("v4 requires explicit --transcript-style raw or e2e")?;
        ensure!(
            cfg!(feature = "v4-portable") || self.v4_mkl_runtime_dir.is_some(),
            "v4 requires --v4-mkl-runtime-dir PATH"
        );
        Ok(Some(V4Selection {
            model,
            style,
            mkl_dir: self.v4_mkl_runtime_dir.clone(),
        }))
    }
}
