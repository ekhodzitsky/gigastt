//! Opt-in ignored test used by the isolated CoreML compute unit diagnostic.
use anyhow::{Context, Result, bail};

use crate::{ExecutionProviderChoice, error::GigasttError, inference::Engine, model::ModelVariant};

fn report_error(error: &GigasttError) {
    eprintln!("probe:category {}", error.code());
}

#[test]
#[ignore = "requires the separate macOS diagnostic runner and pinned v3 pack"]
fn test_explicit_coreml_compute_unit_probe() -> Result<()> {
    // libtest writes the test name without a trailing newline under --nocapture.
    eprintln!("\nprobe:stage configuration");
    let mode = std::env::var("GIGASTT_COREML_DIAGNOSTIC_MODE")?;
    let (provider, expected) = match mode.as_str() {
        "cpu-and-ne" | "cpu-only" => (ExecutionProviderChoice::Coreml, "coreml"),
        "ort-cpu" => (ExecutionProviderChoice::Cpu, "cpu"),
        _ => anyhow::bail!("invalid diagnostic mode"),
    };
    let models = std::env::var("GIGASTT_COREML_DIAGNOSTIC_MODELS")?;
    let fixture = std::env::var("GIGASTT_COREML_DIAGNOSTIC_FIXTURE")?;
    eprintln!("probe:native {}", ort::info());
    eprintln!("probe:stage engine_load");
    let load = Engine::load_with_execution_provider(
        &models,
        Some(ModelVariant::Rnnt),
        1,
        1,
        0,
        2,
        None,
        provider,
    )
    .inspect_err(report_error);
    let engine = match load {
        Err(error @ GigasttError::Inference { .. }) => {
            let record = anyhow::Error::from(error);
            eprintln!("probe:typed-encoder-inference {record:#}");
            return Err(record).context("probe: initialization or warmup failed");
        }
        result => result.context("probe: initialization or warmup failed")?,
    };
    eprintln!("probe:stage provider_check");
    match engine.execution_provider() {
        "cpu" => eprintln!("probe:engine-provider cpu"),
        "coreml" => eprintln!("probe:engine-provider coreml"),
        _ => {}
    }
    if engine.execution_provider() != expected {
        eprintln!("probe:category provider_mismatch");
        bail!("wrong explicit provider");
    }
    eprintln!("probe:stage pool_checkout");
    let mut slot = engine
        .pool
        .checkout_blocking()
        .inspect_err(|_| eprintln!("probe:category pool_error"))?;
    eprintln!("probe:stage transcribe");
    let result = engine
        .transcribe_file(&fixture, &mut slot)
        .inspect_err(report_error)?;
    eprintln!("probe:stage transcript_check");
    if result.text != "шестьдесят тысяч тенге сколько будет стоить"
    {
        eprintln!("probe:category transcript_mismatch");
        bail!("pinned reference transcript differs");
    }
    println!("probe:text {}", result.text);
    println!("probe:success {expected}");
    Ok(())
}
