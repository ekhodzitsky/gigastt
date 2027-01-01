use super::{reload::checked_builder, *};
use gigastt_core::test_support;
use std::sync::Arc;

#[tokio::test]
async fn test_jobs_file_zero_context_startup_requires_jobs() {
    let result = run_with_config_loading_reloadable_and_job_context(
        ServerConfig::local(0),
        None,
        async { anyhow::bail!("unexpected model load") },
        None,
        true,
    )
    .await;
    assert!(result.is_err_and(|e| format!("{e:#}").contains("requires --enable-jobs")));
}

#[test]
fn test_jobs_file_zero_context_reload_checks_actual_engine() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    test_support::write_rnnt_layout(tmp.path())?;
    let reload = |windows, enabled| {
        let dir = tmp.path().to_owned();
        let builder: http::EngineBuilder = Arc::new(move || {
            Ok(test_support::load_rnnt_engine(&dir, 1)?.with_file_window_concurrency(windows))
        });
        let build = checked_builder(Some(builder), enabled).context("missing builder")?;
        build()
    };
    reload(2, false)?;
    let err = reload(2, true)
        .err()
        .context("accepted incompatible engine")?;
    assert_eq!(err.to_string(), "--jobs-file-zero-context");
    reload(1, true)?;
    Ok(())
}

#[test]
fn test_startup_validates_overrides_before_binding() {
    for (file, explicit) in [(1, 0), (0, 1)] {
        let mut config = ServerConfig::local(0);
        config.limits.rate_limit_per_minute = file;
        config.limits.rate_limit_burst = 0;
        let mut startup = ServerStartup::default();
        startup.overrides.rate_limit_per_minute = Some(explicit);
        assert_eq!(startup.configure(config).is_ok(), explicit == 0);
    }
}
