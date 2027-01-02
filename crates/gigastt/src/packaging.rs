//! `download` / `quantize` / `cache-gc` command bodies.

use anyhow::Context;
use gigastt_core::model;
#[cfg(feature = "quantize")]
use gigastt_core::model::ModelVariant;
use std::{io::Write, path::Path};

/// Packaging: rebuild INT8 encoder from a local FP32 ONNX (no download).
#[cfg(feature = "quantize")]
pub(crate) fn run_quantize(
    model_dir: String,
    force: bool,
    quantize_conv: bool,
    requested: Option<ModelVariant>,
) -> anyhow::Result<()> {
    // Rebuild only with explicit replacement; an existing file may use a
    // different recipe, so a no-op must not claim successful conversion.
    let dir = std::path::Path::new(&model_dir);
    model::reject_versioned_pack(dir)?;
    let resolved = requested
        .or_else(|| model::ModelVariant::detect_in_dir(dir))
        .unwrap_or_default();
    let input = dir.join(resolved.encoder_file());
    let output = dir.join(resolved.encoder_int8_file());
    if output.exists() && !force {
        anyhow::bail!(
            "INT8 encoder already exists at {}. Use --force to rebuild it.",
            output.display()
        );
    }
    if !input.is_file() {
        anyhow::bail!(
            "FP32 encoder not found at {} — `quantize` needs the FP32 ONNX as packaging source. \
             For runtime, use `gigastt download` (lean INT8 only).",
            input.display()
        );
    }
    if !quantize_conv {
        tracing::info!("Leaving Conv in FP32; quantizing MatMul and Gemm only");
    }
    let ops = gigastt_core::quantize::QuantizeOps {
        conv: quantize_conv,
    };
    gigastt_core::quantize::quantize_model_with(&input, &output, ops)?;
    tracing::info!("Quantized model saved to {}", output.display());
    Ok(())
}

fn report(line: std::fmt::Arguments<'_>) -> anyhow::Result<()> {
    writeln!(std::io::stdout().lock(), "{line}").context("failed to write stdout")
}

/// Report each cache prune before proceeding. A failed write stops later stages.
pub(crate) fn run_cache_gc(
    model_dir: String,
    dry_run: bool,
    dedupe: bool,
    optimized_cache_dir: Option<String>,
) -> anyhow::Result<()> {
    let dir = Path::new(&model_dir);
    let prune = match optimized_cache_dir {
        Some(path) => model::prune_optimized_cache_dir(Path::new(&path), dir, dry_run)?,
        None => model::prune_optimized_cache(dir, dry_run)?,
    };
    let action = if dry_run { "would free" } else { "freed" };
    report(format_args!(
        "optimized_cache: kept {} graph(s), removed {} ({action} {:.1} MiB)",
        prune.kept.len(),
        prune.removed.len(),
        prune.freed_bytes as f64 / (1024.0 * 1024.0),
    ))?;
    for p in &prune.removed {
        report(format_args!("  - {}", p.display()))?;
    }
    prune_coreml(dir, dry_run, action)?;
    if dedupe {
        let d = model::dedupe_model_dir(dir, dry_run)?;
        report(format_args!(
            "dedupe: {} group(s), {} hardlink(s), {action} {:.1} MiB",
            d.groups,
            d.hardlinked,
            d.freed_bytes as f64 / (1024.0 * 1024.0),
        ))?;
    }
    Ok(())
}

fn prune_coreml(dir: &Path, dry_run: bool, action: &str) -> anyhow::Result<()> {
    let coreml = model::prune_coreml_cache(dir, dry_run)?;
    let kept = match coreml.kept {
        Some(_) => "current",
        None => "none",
    };
    report(format_args!(
        "coreml_cache: kept {kept}, removed {} stale ({action} {:.1} MiB)",
        coreml.removed.len(),
        coreml.freed_bytes as f64 / (1024.0 * 1024.0),
    ))?;
    for p in &coreml.removed {
        report(format_args!("  - {}", p.display()))?;
    }
    Ok(())
}

async fn fetch_assets(args: crate::DownloadArgs, explicit_variant: bool) -> anyhow::Result<()> {
    let model_dir = args.model_dir;
    let manifest = std::path::Path::new(&model_dir).join(model::MANIFEST_FILE);
    let requested = (explicit_variant || !manifest.try_exists()?).then_some(args.model_variant);
    model::ensure_model_variant(requested, &model_dir).await?;
    #[cfg(feature = "diarization-runtime")]
    if !args.skip_diarization {
        model::ensure_speaker_model(&model_dir).await?;
    }
    #[cfg(feature = "ane")]
    if args.ane {
        let ane_dir = model::default_ane_model_dir();
        model::ensure_ane_packages(&ane_dir).await?;
        tracing::info!("ANE encoder packages ready at {ane_dir}");
    }
    tracing::info!("Model ready at {model_dir}");
    Ok(())
}

async fn interrupted() {
    // Registration failure must not abort a healthy download.
    if let Err(error) = tokio::signal::ctrl_c().await {
        tracing::warn!("Failed to listen for Ctrl-C: {error}");
        std::future::pending::<()>().await;
    }
}

fn report_download(model_dir: String, result: anyhow::Result<()>) {
    match result {
        Ok(()) => {
            model::emit_progress_event(&model::ProgressEvent::Done { model_dir });
        }
        Err(e) => {
            let kind = model::classify_download_error(&e);
            model::emit_progress_event(&model::ProgressEvent::Error {
                kind,
                message: format!("{e:#}"),
            });
            // Same rendering anyhow's `Termination` would print,
            // then the documented per-kind exit code (all != 0).
            eprintln!("Error: {e:?}");
            std::process::exit(kind.exit_code());
        }
    }
}

/// Keep synchronous hashing off the task that listens for Ctrl-C.
pub(crate) async fn run_download(
    args: crate::DownloadArgs,
    matches: &clap::ArgMatches,
) -> anyhow::Result<()> {
    let explicit_variant = matches
        .subcommand_matches("download")
        .and_then(|m| m.value_source("model_variant"))
        != Some(clap::parser::ValueSource::DefaultValue);
    model::set_progress_mode(args.progress);
    let model_dir = args.model_dir.clone();
    tokio::select! {
        joined = tokio::spawn(fetch_assets(args, explicit_variant)) => {
            let result = joined.map_err(|e| anyhow::anyhow!("download task failed: {e}")).and_then(|r| r);
            report_download(model_dir, result);
        }
        _ = interrupted() => {
            model::emit_progress_event(&model::ProgressEvent::Error {
                kind: model::ProgressErrorKind::Interrupted,
                message: "interrupted by SIGINT".to_string(),
            });
            eprintln!("Interrupted by Ctrl-C");
            std::process::exit(model::ProgressErrorKind::Interrupted.exit_code());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
