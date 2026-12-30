//! Resolve server limits and construct the same engine for startup and reload.

use super::{ServeArgs, ServeProfile, ensure_bind_allowed, ensure_metrics_bind_allowed};
use anyhow::{Context, Result};
use clap::{ArgMatches, parser::ValueSource};
use gigastt::boot::EngineRecipe;
use gigastt::server::{self, EngineBuilder, OriginPolicy, RuntimeLimits, ServerConfig};
use gigastt_core::error::GigasttError;
use gigastt_core::inference::Engine;
use gigastt_core::model::{self, ModelVariant};

pub(super) fn jobs_override(serve: &ArgMatches, enabled: bool) -> Option<bool> {
    (serve.value_source("enable_jobs")? != ValueSource::DefaultValue).then_some(enabled)
}

fn configure(args: &mut ServeArgs, serve_m: &ArgMatches) -> Result<ServerConfig> {
    if args.profile == ServeProfile::Edge {
        if serve_m.value_source("pool_size") == Some(ValueSource::DefaultValue) {
            args.pool_size = 1;
        }
        if serve_m.value_source("vad") == Some(ValueSource::DefaultValue) {
            args.vad = true;
        }
        tracing::info!(
            pool_size = args.pool_size,
            vad = args.vad,
            "serve profile=edge (pool/vad defaults applied when unset)"
        );
    }
    ensure_bind_allowed(&args.host, args.bind_all)?;
    let limits = build_limits(args, jobs_override(serve_m, args.enable_jobs))?;
    anyhow::ensure!(
        !args.jobs_file_zero_context || limits.jobs_enabled,
        "--jobs-file-zero-context requires --enable-jobs"
    );
    anyhow::ensure!(
        !args.jobs_file_zero_context
            || (!args.vad
                && args.file_window_concurrency <= 1
                && args.hotwords.hotwords_file.is_none()
                && !args.hotwords.hotwords_default),
        "--jobs-file-zero-context requires VAD off, serial file windows and no configured hotwords"
    );
    let metrics_listen = args
        .metrics_listen
        .unwrap_or_else(server::config::default_metrics_listen);
    ensure_metrics_bind_allowed(args.metrics, &metrics_listen, args.bind_all)?;
    Ok(take_server_config(args, limits, metrics_listen))
}

pub(crate) async fn run_serve(
    matches: &ArgMatches,
    mut args: ServeArgs,
    v4_selection: Option<crate::v4_cli::V4Selection>,
) -> Result<()> {
    anyhow::ensure!(
        v4_selection.is_some() || args.v4_streaming_model_dir.is_none(),
        "--v4-streaming-model-dir requires --model-family gigaam_v4"
    );
    let serve_m = matches.subcommand_matches("serve").context("serve args")?;
    let server_config = configure(&mut args, serve_m)?;
    if let Some(selection) = v4_selection {
        let models = crate::v4_cli::ServerModels {
            model_dir: args.model_dir,
            file_vad_model: args.v4_file_vad_model,
            streaming_dir: args.v4_streaming_model_dir,
            future_context_ms: args.v4_streaming_future_context_ms.unwrap_or(320),
        };
        return crate::v4_cli::serve(selection, models, server_config).await;
    }

    let sidecar = args.stream_ctc_model_dir.take();
    let jobs_file_zero_context = args.jobs_file_zero_context;
    let recipe = engine_recipe(args);
    validate_stream_ctc_recipe(&recipe, sidecar.as_deref())?;
    let build_engine = make_engine_builder(recipe.clone(), sidecar);
    server::run_with_config_loading_reloadable_and_job_context(
        server_config,
        None,
        load_engine(recipe, build_engine.clone()),
        Some(build_engine),
        jobs_file_zero_context,
    )
    .await
}

fn engine_recipe(args: ServeArgs) -> EngineRecipe {
    EngineRecipe {
        model_dir: args.model_dir,
        model_variant: args.model_variant,
        punctuation: args.punctuation,
        punct_model_dir: args.punct_model_dir,
        itn: args.itn,
        hotwords_file: args.hotwords.hotwords_file,
        hotwords_default: args.hotwords.hotwords_default,
        hotwords_boost: args.hotwords.hotwords_boost,
        vad: args.vad,
        vad_threshold: args.silero.vad_threshold,
        vad_min_silence_ms: args.silero.vad_min_silence_ms,
        vad_model_dir: args.silero.vad_model_dir,
        encoder_intra_threads: args.encoder_intra_threads,
        pool_size: args.pool_size,
        pool_min_size: args.pool_min_size,
        batch_pool_size: args.batch_pool_size,
        // INT8-only: never on-device-quantize from FP32 at serve time.
        quantize: false,
        skip_quantize: true,
        endpoint_mode: Some(args.endpoint_mode),
        endpoint_silence_ms: Some(args.endpoint_silence_ms),
        stream_max_window_secs: Some(args.stream_max_window_secs),
        stream_stable_prefix: args.stream_stable_prefix,
        file_window_concurrency: args.file_window_concurrency.max(1),
        optimized_cache_dir: args.optimized_cache_dir,
        execution_provider: args.execution_provider,
    }
}

// Keep the bootstrap probes responsive while loading the initial model.
async fn load_engine(recipe: EngineRecipe, build: EngineBuilder) -> Result<Engine> {
    let resolved = model::ensure_model_variant(recipe.model_variant, &recipe.model_dir).await?;
    recipe.ensure_side_assets(resolved).await;
    tokio::task::spawn_blocking(move || build())
        .await
        .context("engine load task panicked")?
}

/// Shared by initial boot and administrative reload; never provisions sidecar assets.
pub(super) fn make_engine_builder(recipe: EngineRecipe, ctc_dir: Option<String>) -> EngineBuilder {
    std::sync::Arc::new(move || {
        validate_stream_ctc_recipe(&recipe, ctc_dir.as_deref())?;
        let sidecar = ctc_dir.as_deref().map(load_ctc_sidecar).transpose()?;
        let mut engine = recipe.build_engine()?;
        if let Some(sidecar) = sidecar {
            engine.attach_ctc_speech_admission(sidecar)?;
            tracing::info!(
                "CPU RNNT streaming CTC confirmation enabled (ml_ctc_large, single-slot)"
            );
        }
        Ok(engine)
    })
}

fn load_ctc_sidecar(path: &str) -> Result<Engine, GigasttError> {
    // Explicit load only: unlike ensure_model_variant, this never downloads files.
    Engine::load_with_execution_provider(
        path,
        Some(ModelVariant::MlCtcLarge),
        1,
        1,
        0,
        1,
        None,
        gigastt_core::ExecutionProviderChoice::Cpu,
    )
}

pub(super) fn validate_stream_ctc_recipe(
    recipe: &EngineRecipe,
    sidecar_dir: Option<&str>,
) -> Result<()> {
    let Some(path) = sidecar_dir else {
        return Ok(());
    };
    anyhow::ensure!(!path.is_empty(), "--stream-ctc-model-dir must not be empty");
    anyhow::ensure!(
        recipe.model_variant == Some(ModelVariant::Rnnt)
            && recipe.execution_provider == gigastt_core::ExecutionProviderChoice::Cpu
            && recipe.pool_size == 1
            && recipe.pool_min_size == 1
            && recipe.batch_pool_size == 0
            && recipe.encoder_intra_threads == Some(1)
            && recipe.file_window_concurrency == 1
            && !recipe.vad
            && recipe.stream_stable_prefix
            && recipe.endpoint_mode.as_deref() == Some("auto"),
        "--stream-ctc-model-dir requires --model-variant rnnt --execution-provider cpu --pool-size 1 --pool-min-size 1 --batch-pool-size 0 --encoder-intra-threads 1, file-window-concurrency 1, stable-prefix on, endpoint-mode auto and VAD off"
    );
    Ok(())
}

pub(super) fn build_limits(args: &ServeArgs, jobs_enabled: Option<bool>) -> Result<RuntimeLimits> {
    let mut limits = if let Some(path) = &args.config {
        server::config::load_config_file(std::path::Path::new(path))?
    } else {
        RuntimeLimits::default()
    };
    limits.idle_timeout_secs = args.idle_timeout_secs.unwrap_or(limits.idle_timeout_secs);
    limits.ws_frame_max_bytes = args.ws_frame_max_bytes.unwrap_or(limits.ws_frame_max_bytes);
    limits.body_limit_bytes = args.body_limit_bytes.unwrap_or(limits.body_limit_bytes);
    limits.rate_limit_per_minute = args
        .rate_limit_per_minute
        .unwrap_or(limits.rate_limit_per_minute);
    limits.rate_limit_burst = args.rate_limit_burst.unwrap_or(limits.rate_limit_burst);
    limits.validate_rate_limit()?;
    limits.max_session_secs = args.max_session_secs.unwrap_or(limits.max_session_secs);
    limits.shutdown_drain_secs = args
        .shutdown_drain_secs
        .unwrap_or(limits.shutdown_drain_secs);
    limits.pool_checkout_timeout_secs = args
        .pool_checkout_timeout_secs
        .unwrap_or(limits.pool_checkout_timeout_secs);
    limits.inference_timeout_secs = args
        .inference_timeout_secs
        .unwrap_or(limits.inference_timeout_secs);
    limits.max_audio_secs = args.max_audio_secs.unwrap_or(limits.max_audio_secs);
    limits.jobs_enabled = jobs_enabled.unwrap_or(limits.jobs_enabled);
    limits.jobs_ttl_secs = args.jobs_ttl_secs.unwrap_or(limits.jobs_ttl_secs);
    limits.jobs_max = args.jobs_max.unwrap_or(limits.jobs_max);
    limits.jobs_max_bytes = args.jobs_max_bytes.unwrap_or(limits.jobs_max_bytes);
    limits.jobs_retry = args.jobs_retry.unwrap_or(limits.jobs_retry);
    Ok(limits)
}

/// Move listener settings into the server while keeping engine options for boot.
pub(super) fn take_server_config(
    args: &mut ServeArgs,
    limits: RuntimeLimits,
    metrics_listen: std::net::SocketAddr,
) -> ServerConfig {
    ServerConfig {
        port: args.port,
        host: std::mem::take(&mut args.host),
        origin_policy: OriginPolicy {
            allow_any: args.cors_allow_any,
            allowed_origins: std::mem::take(&mut args.allow_origin),
        },
        limits,
        metrics_enabled: args.metrics,
        metrics_listen,
        trust_proxy: args.trust_proxy,
        config_path: args.config.take().map(Into::into),
        batch_pool_size: args.batch_pool_size,
    }
}
