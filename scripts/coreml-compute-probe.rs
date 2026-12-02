//! Opt-in ignored test used by the isolated CoreML compute unit diagnostic.
use anyhow::{Context, Result, ensure};

use crate::{ExecutionProviderChoice, error::GigasttError, inference::Engine, model::ModelVariant};

#[test]
#[ignore = "requires the separate macOS diagnostic runner and pinned v3 pack"]
fn test_explicit_coreml_compute_unit_probe() -> Result<()> {
    let mode = std::env::var("GIGASTT_COREML_DIAGNOSTIC_MODE")?;
    let (provider, expected) = match mode.as_str() {
        "cpu-and-ne" | "cpu-only" => (ExecutionProviderChoice::Coreml, "coreml"),
        "ort-cpu" => (ExecutionProviderChoice::Cpu, "cpu"),
        _ => anyhow::bail!("invalid diagnostic mode"),
    };
    let models = std::env::var("GIGASTT_COREML_DIAGNOSTIC_MODELS")?;
    let fixture = std::env::var("GIGASTT_COREML_DIAGNOSTIC_FIXTURE")?;
    eprintln!("probe:native {}", ort::info());
    let load = Engine::load_with_execution_provider(
        &models,
        Some(ModelVariant::Rnnt),
        1,
        1,
        0,
        2,
        None,
        provider,
    );
    let engine = match load {
        Err(error @ GigasttError::Inference { .. }) => {
            let record = anyhow::Error::from(error);
            eprintln!("probe:typed-encoder-inference {record:#}");
            return Err(record).context("probe: initialization or warmup failed");
        }
        result => result.context("probe: initialization or warmup failed")?,
    };
    ensure!(
        engine.execution_provider() == expected,
        "wrong explicit provider"
    );
    let mut slot = engine.pool.checkout_blocking()?;
    let result = engine.transcribe_file(&fixture, &mut slot)?;
    ensure!(
        result.text == "шестьдесят тысяч тенге сколько будет стоить",
        "pinned reference transcript differs"
    );
    println!("probe:text {}", result.text);
    println!("probe:success {expected}");
    Ok(())
}
