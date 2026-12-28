use super::ServeArgs;
use super::bind::is_loopback_host;
use super::{build_limits, ensure_bind_allowed, ensure_metrics_bind_allowed, take_server_config};
use crate::test_env::isolated_env_test;
use gigastt::server::RuntimeLimits;

#[test]
fn test_is_loopback_host_recognises_common_forms() {
    assert!(is_loopback_host("127.0.0.1"));
    assert!(is_loopback_host("localhost"));
    assert!(is_loopback_host("::1"));
    assert!(is_loopback_host("[::1]"));
    assert!(is_loopback_host("127.0.0.2")); // loopback /8
    assert!(!is_loopback_host("0.0.0.0"));
    assert!(!is_loopback_host("192.168.1.10"));
    assert!(!is_loopback_host("example.com"));
}

#[test]
fn test_ensure_bind_allowed_loopback_ok() {
    ensure_bind_allowed("127.0.0.1", false).expect("loopback must be allowed");
    ensure_bind_allowed("localhost", false).expect("localhost must be allowed");
}

#[test]
fn test_ensure_bind_allowed_explicit_flag_ok() {
    ensure_bind_allowed("0.0.0.0", true).expect("explicit --bind-all must pass");
}

#[test]
fn test_ensure_metrics_bind_allowed_disabled_skips_gate() {
    // Metrics off: no listener is bound, so even a wildcard address needs
    // no consent.
    let addr = "0.0.0.0:9090".parse().unwrap();
    ensure_metrics_bind_allowed(false, &addr, false)
        .expect("disabled metrics listener must skip the gate");
}

#[test]
fn test_is_loopback_host_ipv6_bracketed() {
    assert!(is_loopback_host("[::1]"));
    assert!(!is_loopback_host("[2001:db8::1]"));
}

// Isolate CLI limits from the environment of the parent test runner.
fn limit_args(flags: &[&str]) -> ServeArgs {
    use clap::{Args, FromArgMatches};
    let matches = ServeArgs::augment_args(clap::Command::new("serve"))
        .mut_args(|arg| arg.env(None))
        .get_matches_from(std::iter::once("serve").chain(flags.iter().copied()));
    ServeArgs::from_arg_matches(&matches).unwrap()
}

#[test]
fn test_build_limits_defaults_when_no_config() {
    let limits = build_limits(&limit_args(&[]), None).unwrap();
    assert_eq!(limits.idle_timeout_secs, 300);
    assert_eq!(limits.ws_frame_max_bytes, 512 * 1024);
}

#[test]
fn test_build_limits_job_overrides() {
    let args = limit_args(&[
        "--enable-jobs",
        "--jobs-ttl-secs=7200",
        "--jobs-max=50",
        "--jobs-max-bytes=2097152",
        "--jobs-retry=5",
    ]);
    let limits = build_limits(&args, Some(args.enable_jobs)).unwrap();
    assert!(limits.jobs_enabled);
    assert_eq!(limits.jobs_ttl_secs, 7200);
    assert_eq!(limits.jobs_max, 50);
    assert_eq!(limits.jobs_max_bytes, 2 * 1024 * 1024);
    assert_eq!(limits.jobs_retry, 5);
}

#[test]
fn test_build_limits_applies_overrides() {
    let args = limit_args(&[
        "--idle-timeout-secs=600",
        "--ws-frame-max-bytes=1024",
        "--body-limit-bytes=10485760",
        "--rate-limit-per-minute=60",
        "--rate-limit-burst=20",
        "--max-session-secs=1800",
        "--shutdown-drain-secs=5",
        "--pool-checkout-timeout-secs=15",
        "--inference-timeout-secs=45",
    ]);
    let limits = build_limits(&args, None).unwrap();
    assert_eq!(limits.idle_timeout_secs, 600);
    assert_eq!(limits.ws_frame_max_bytes, 1024);
    assert_eq!(limits.body_limit_bytes, 10 * 1024 * 1024);
    assert_eq!(limits.rate_limit_per_minute, 60);
    assert_eq!(limits.rate_limit_burst, 20);
    assert_eq!(limits.max_session_secs, 1800);
    assert_eq!(limits.shutdown_drain_secs, 5);
    assert_eq!(limits.pool_checkout_timeout_secs, 15);
    assert_eq!(limits.inference_timeout_secs, 45);
}

fn limits_from_file(toml: &str, jobs: Option<bool>) -> anyhow::Result<RuntimeLimits> {
    let file = tempfile::NamedTempFile::new()?;
    std::fs::write(file.path(), toml)?;
    let args = limit_args(&["--config", file.path().to_str().unwrap()]);
    build_limits(&args, jobs)
}

fn jobs_enabled(toml: &str, flag: Option<&str>) -> bool {
    use clap::CommandFactory;
    let argv = ["gigastt", "serve"].into_iter().chain(flag);
    let matches = crate::Cli::command().try_get_matches_from(argv).unwrap();
    let serve = matches.subcommand_matches("serve").unwrap();
    let jobs = super::jobs_override(serve, serve.get_flag("enable_jobs"));
    limits_from_file(toml, jobs).unwrap().jobs_enabled
}

isolated_env_test!(test_jobs_precedence,
    [("GIGASTT_ENABLE_JOBS", None)] => {
        assert!(!jobs_enabled("", None));
        assert!(jobs_enabled("jobs_enabled = true", None));
    },
    [("GIGASTT_ENABLE_JOBS", Some("false"))] => {
        assert!(!jobs_enabled("jobs_enabled = true", None));
        assert!(jobs_enabled("jobs_enabled = false", Some("--enable-jobs")));
    },
    [("GIGASTT_ENABLE_JOBS", Some("true"))] => {
        assert!(jobs_enabled("jobs_enabled = false", None));
    },
);

#[test]
fn test_build_limits_with_valid_config_file() {
    let limits = limits_from_file("idle_timeout_secs = 123", None).unwrap();
    assert_eq!(limits.idle_timeout_secs, 123);
}

#[test]
fn test_explicit_zero_overrides_configured_audio_limit() {
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), "max_audio_secs = 30").unwrap();
    let path = file.path().to_str().unwrap();
    let inherited = limit_args(&["--config", path]);
    let unlimited = limit_args(&["--config", path, "--max-audio-secs=0"]);
    assert_eq!(build_limits(&inherited, None).unwrap().max_audio_secs, 30);
    assert_eq!(build_limits(&unlimited, None).unwrap().max_audio_secs, 0);
}

#[test]
fn test_build_limits_with_invalid_config_file() {
    assert!(limits_from_file("not valid toml {{{", None).is_err());
}

fn limits_with_rate(rpm: u32, burst: u32) -> anyhow::Result<RuntimeLimits> {
    let args = limit_args(&[
        &format!("--rate-limit-per-minute={rpm}"),
        &format!("--rate-limit-burst={burst}"),
    ]);
    build_limits(&args, None)
}

#[test]
fn test_build_limits_rejects_zero_burst_with_nonzero_rpm() {
    let error = limits_with_rate(30, 0).unwrap_err();
    assert!(error.to_string().contains("rate-limit-burst"));
}

#[test]
fn test_build_limits_allows_zero_rpm() {
    let limits = limits_with_rate(0, 0).unwrap();
    assert_eq!(limits.rate_limit_per_minute, 0);
    assert_eq!(limits.rate_limit_burst, 0);
}

#[test]
fn test_take_server_config_preserves_engine_options() {
    let mut args = limit_args(&[
        "--port=1234",
        "--host=127.0.0.2",
        "--allow-origin=https://app.example.com",
        "--metrics",
        "--metrics-listen=127.0.0.1:9099",
        "--trust-proxy",
        "--config=/tmp/config.toml",
        "--batch-pool-size=2",
    ]);
    let limits = RuntimeLimits {
        idle_timeout_secs: 456,
        ..Default::default()
    };
    let listen = args.metrics_listen.unwrap();
    let cfg = take_server_config(&mut args, limits, listen);
    assert_eq!(cfg.port, 1234);
    assert_eq!(cfg.metrics_listen.port(), 9099);
    assert_eq!(cfg.host, "127.0.0.2");
    assert_eq!(cfg.batch_pool_size, 2);
    assert_eq!(args.batch_pool_size, cfg.batch_pool_size);
    assert_eq!(
        cfg.origin_policy.allowed_origins,
        ["https://app.example.com"]
    );
    assert!(!cfg.origin_policy.allow_any);
    assert!(cfg.metrics_enabled);
    assert!(cfg.trust_proxy);
    assert_eq!(
        cfg.config_path,
        Some(std::path::PathBuf::from("/tmp/config.toml"))
    );
    assert_eq!(cfg.limits.idle_timeout_secs, 456);
}

isolated_env_test!(test_ensure_bind_allowed_non_loopback_requires_flag,
    [("GIGASTT_ALLOW_BIND_ANY", None)] => {
        let result = ensure_bind_allowed("0.0.0.0", false);
        assert!(
            result.is_err(),
            "0.0.0.0 without --bind-all must be rejected"
        );
    },
);

#[test]
fn test_ensure_metrics_bind_allowed_loopback_ok() {
    let addr = "127.0.0.1:9090".parse().unwrap();
    ensure_metrics_bind_allowed(true, &addr, false).expect("loopback metrics bind must be allowed");
}

isolated_env_test!(test_ensure_metrics_bind_allowed_non_loopback_requires_flag,
    [("GIGASTT_ALLOW_BIND_ANY", None)] => {
        let addr = "0.0.0.0:9090".parse().unwrap();
        let result = ensure_metrics_bind_allowed(true, &addr, false);
        assert!(
            result.is_err(),
            "0.0.0.0 metrics bind without --bind-all must be rejected"
        );
    },
);

#[test]
fn test_ensure_metrics_bind_allowed_explicit_flag_ok() {
    let addr = "0.0.0.0:9090".parse().unwrap();
    ensure_metrics_bind_allowed(true, &addr, true)
        .expect("explicit --bind-all must allow the metrics bind");
}

isolated_env_test!(test_ensure_bind_allowed_env_opt_in,
    [("GIGASTT_ALLOW_BIND_ANY", Some("1"))] => {
        let result = ensure_bind_allowed("0.0.0.0", false);
        assert!(result.is_ok(), "env opt-in must allow non-loopback bind");
    },
);

fn ctc_recipe() -> gigastt::boot::EngineRecipe {
    use gigastt::boot::{EngineRecipe, ItnMode, PunctuationMode};
    let mut r = EngineRecipe::offline(
        "/primary".into(),
        Some(gigastt_core::model::ModelVariant::Rnnt),
        PunctuationMode::Off,
        "/punct".into(),
        ItnMode::Off,
        None,
        false,
        None,
        false,
        None,
        None,
        "/vad".into(),
        Some(1),
        1,
    );
    r.execution_provider = gigastt_core::ExecutionProviderChoice::Cpu;
    r.endpoint_mode = Some("auto".into());
    r.stream_stable_prefix = true;
    r
}

#[test]
fn test_stream_ctc_envelope_and_default_off() {
    let r = ctc_recipe();
    assert!(super::validate_stream_ctc_recipe(&r, Some("/ctc")).is_ok());
    let mut invalid = Vec::new();
    let mut v = r.clone();
    v.pool_size = 2;
    invalid.push(v);
    let mut v = r.clone();
    v.pool_min_size = 0;
    invalid.push(v);
    let mut v = r.clone();
    v.batch_pool_size = 1;
    invalid.push(v);
    let mut v = r.clone();
    v.encoder_intra_threads = None;
    invalid.push(v);
    let mut v = r.clone();
    v.encoder_intra_threads = Some(2);
    invalid.push(v);
    let mut v = r.clone();
    v.model_variant = None;
    invalid.push(v);
    let mut v = r.clone();
    v.model_variant = Some(gigastt_core::model::ModelVariant::MlCtcLarge);
    invalid.push(v);
    let mut v = r.clone();
    v.execution_provider = gigastt_core::ExecutionProviderChoice::Auto;
    invalid.push(v);
    let mut v = r.clone();
    v.vad = true;
    invalid.push(v);
    let mut v = r.clone();
    v.stream_stable_prefix = false;
    invalid.push(v);
    let mut v = r.clone();
    v.endpoint_mode = Some("assistant".into());
    invalid.push(v);
    let mut v = r.clone();
    v.file_window_concurrency = 2;
    invalid.push(v);
    for r in invalid {
        assert!(super::validate_stream_ctc_recipe(&r, Some("/ctc")).is_err());
        assert!(super::validate_stream_ctc_recipe(&r, None).is_ok());
    }
    assert!(super::validate_stream_ctc_recipe(&r, Some("")).is_err());
}

#[test]
fn test_stream_ctc_boot_and_reload_fail_closed_on_missing_sidecar() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("not-downloaded");
    let path = path.to_str().unwrap();
    let builder = super::make_engine_builder(ctc_recipe(), Some(path.into()));
    let reload = builder.clone();
    for build in [builder, reload] {
        let error = match build() {
            Ok(_) => panic!("missing model accepted"),
            Err(e) => e,
        };
        assert!(matches!(
            error.downcast_ref::<gigastt_core::error::GigasttError>(),
            Some(gigastt_core::error::GigasttError::ModelLoad { .. })
        ));
        assert!(
            !std::path::Path::new(path).exists(),
            "must not download/create missing model directory"
        );
    }
}
