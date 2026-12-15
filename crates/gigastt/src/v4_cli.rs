//! Explicit family selection, isolated from the legacy model variant recipe.
use anyhow::{Result, ensure};
use clap::Args;
use gigastt_core::{
    inference::v4::LanguageHint,
    model::{PackHead, TranscriptStyle},
};
use std::path::PathBuf;

mod validation;
#[cfg(test)]
use validation::validate_command;
pub(crate) use validation::validate_requested_profile;

#[cfg(all(
    feature = "v4-mkl",
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
))]
mod native;
#[cfg(all(
    feature = "v4-mkl",
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
))]
pub(crate) use native::{batch_transcribe_fn, serve, transcribe};

#[cfg(not(all(
    feature = "v4-mkl",
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
)))]
mod unsupported;
#[cfg(not(all(
    feature = "v4-mkl",
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
)))]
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
    /// Explicit recognition head (RNNT or v4 CTC; Multilingual-v2 is RNNT only).
    #[arg(long, global=true, env="GIGASTT_MODEL_HEAD", value_parser=["rnnt","ctc"])]
    model_head: Option<String>,
    /// Explicit v4 transcript style (raw or e2e).
    #[arg(long, global=true, env="GIGASTT_TRANSCRIPT_STYLE", value_parser=["raw","e2e"])]
    transcript_style: Option<String>,
    /// FP32 only. Optional for gigaam_v4, required for gigaam_multilingual_v2.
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
    /// Operator-supplied verified v4 MKL runtime directory.
    #[arg(
        long,
        global = true,
        env = "GIGASTT_V4_MKL_RUNTIME_DIR",
        value_name = "PATH"
    )]
    v4_mkl_runtime_dir: Option<PathBuf>,
}

pub(crate) struct V4Selection {
    pub head: PackHead,
    pub style: TranscriptStyle,
    pub mkl_dir: PathBuf,
    pub multilingual_hint: Option<LanguageHint>,
}

impl V4Selection {
    fn supports_gigaam_vad(&self) -> bool {
        self.style == TranscriptStyle::Raw
            && self.head == PackHead::Rnnt
            && self.multilingual_hint.is_none()
    }
}

impl FamilyArgs {
    pub(crate) fn resolve(&self) -> Result<Option<V4Selection>> {
        let multilingual = self.model_family.as_deref() == Some("gigaam_multilingual_v2");
        ensure!(
            multilingual || self.language_hint.is_none(),
            "--language-hint requires --model-family gigaam_multilingual_v2"
        );
        if !multilingual && self.model_family.as_deref() != Some("gigaam_v4") {
            ensure!(
                self.model_head.is_none()
                    && self.transcript_style.is_none()
                    && self.model_precision.is_none()
                    && self.v4_mkl_runtime_dir.is_none(),
                "v4 model head/style/precision/runtime options require --model-family gigaam_v4"
            );
            return Ok(None);
        }
        ensure!(
            !multilingual || self.model_precision.as_deref() == Some("fp32"),
            "Multilingual-v2 requires explicit --model-precision fp32"
        );
        self.selection(multilingual).map(Some)
    }

    fn selection(&self, multilingual: bool) -> Result<V4Selection> {
        let head = match self.model_head.as_deref() {
            Some("rnnt") => PackHead::Rnnt,
            Some("ctc") if !multilingual => PackHead::Ctc,
            _ => anyhow::bail!(
                "v4 requires explicit --model-head rnnt or ctc; Multilingual-v2 requires rnnt"
            ),
        };
        let style = match self.transcript_style.as_deref() {
            Some("raw") => TranscriptStyle::Raw,
            Some("e2e") => TranscriptStyle::E2e,
            _ => anyhow::bail!("v4 requires explicit --transcript-style raw or e2e"),
        };
        let mkl_dir = self
            .v4_mkl_runtime_dir
            .clone()
            .ok_or_else(|| anyhow::anyhow!("v4 requires --v4-mkl-runtime-dir PATH"))?;
        Ok(V4Selection {
            head,
            style,
            mkl_dir,
            multilingual_hint: multilingual.then(|| self.language_hint.unwrap_or_default()),
        })
    }
}
