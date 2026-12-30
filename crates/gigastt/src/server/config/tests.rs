use super::*;

fn reload(text: &str, jobs_enabled: bool) -> anyhow::Result<RuntimeLimits> {
    let file = tempfile::NamedTempFile::new()?;
    std::fs::write(file.path(), text)?;
    let active = RuntimeLimits {
        jobs_enabled,
        ..Default::default()
    };
    load_reload_config(file.path(), &active, LimitOverrides::default())
}

#[test]
fn test_runtime_limits_default_rate_limit_disabled() {
    let limits = RuntimeLimits::default();
    assert_eq!(
        limits.rate_limit_per_minute, 0,
        "rate limiting must be off by default (privacy-first)"
    );
    assert_eq!(limits.rate_limit_burst, 10, "default burst size must be 10");
}

#[test]
fn test_runtime_limits_default_jobs() {
    let limits = RuntimeLimits::default();
    assert!(!limits.jobs_enabled);
    assert_eq!(limits.jobs_ttl_secs, 3600);
    assert_eq!(limits.jobs_max, 100);
    assert_eq!(limits.jobs_max_bytes, 512 * 1024 * 1024);
    assert_eq!(limits.jobs_retry, 3);
}

#[test]
fn test_max_audio_secs_default_unlimited_and_opt_mapping() {
    let limits = RuntimeLimits::default();
    assert_eq!(limits.max_audio_secs, 0, "audio is unlimited by default");
    assert_eq!(limits.max_audio_secs_opt(), None);
    let capped = RuntimeLimits {
        max_audio_secs: 600,
        ..Default::default()
    };
    assert_eq!(capped.max_audio_secs_opt(), Some(600.0));
}

#[test]
fn test_runtime_limits_default_session_and_drain() {
    let limits = RuntimeLimits::default();
    assert_eq!(limits.max_session_secs, 3600, "one-hour session cap");
    assert_eq!(limits.shutdown_drain_secs, 10, "drain within 30 s");
}

#[test]
fn test_supported_rates_contains_common() {
    for rate in [8000, 16000, 48000] {
        assert!(SUPPORTED_RATES.contains(&rate), "missing {rate} Hz");
    }
}

#[test]
fn test_default_sample_rate_in_supported() {
    assert!(
        SUPPORTED_RATES.contains(&DEFAULT_SAMPLE_RATE),
        "DEFAULT_SAMPLE_RATE ({DEFAULT_SAMPLE_RATE}) must be present in SUPPORTED_RATES"
    );
}

#[test]
fn test_loopback_origin_matcher() {
    assert!(is_loopback_origin("http://localhost"));
    assert!(is_loopback_origin("https://localhost:3000"));
    assert!(is_loopback_origin("http://127.0.0.1:9876"));
    assert!(is_loopback_origin("HTTPS://127.0.0.1")); // case-insensitive
    assert!(is_loopback_origin("http://[::1]:9876"));
    assert!(!is_loopback_origin("https://evil.example.com"));
    assert!(!is_loopback_origin("http://192.168.1.10"));
    // Foiled prefix spoof: host must be exactly localhost / 127.0.0.1 / [::1]
    assert!(!is_loopback_origin("http://localhost.evil.example.com"));
}

#[test]
fn test_origin_policy_default_denies_third_party() {
    let policy = OriginPolicy::loopback_only();
    assert!(matches!(
        policy.evaluate(Some("https://evil.example.com")),
        OriginVerdict::Denied
    ));
}

#[test]
fn test_origin_policy_allows_loopback_by_default() {
    let policy = OriginPolicy::loopback_only();
    assert!(matches!(
        policy.evaluate(Some("http://localhost:3000")),
        OriginVerdict::Allowed(_)
    ));
}

#[test]
fn test_origin_policy_allows_listed_origin() {
    let policy = OriginPolicy {
        allow_any: false,
        allowed_origins: vec!["https://app.example.com".into()],
    };
    assert!(matches!(
        policy.evaluate(Some("https://app.example.com")),
        OriginVerdict::Allowed(_)
    ));
    // Trailing-path mutations are not a match — allowlist is exact origin only.
    assert!(matches!(
        policy.evaluate(Some("https://app.example.com.evil.com")),
        OriginVerdict::Denied
    ));
}

#[test]
fn test_origin_policy_allow_any_short_circuits() {
    let policy = OriginPolicy {
        allow_any: true,
        allowed_origins: vec![],
    };
    assert!(matches!(
        policy.evaluate(Some("https://anything.example.com")),
        OriginVerdict::Allowed(_)
    ));
}

#[test]
fn test_runtime_limits_from_toml() {
    let toml_str = r#"
        idle_timeout_secs = 600
        rate_limit_per_minute = 120
    "#;
    let cfg: RuntimeLimitsConfig = toml::from_str(toml_str).unwrap();
    assert_eq!(cfg.idle_timeout_secs, 600);
    assert_eq!(cfg.rate_limit_per_minute, 120);
    assert_eq!(cfg.max_session_secs, 3600);
}

#[test]
fn test_runtime_limits_config_to_limits() {
    let cfg = RuntimeLimitsConfig::default();
    let limits: RuntimeLimits = cfg.into();
    let defaults = RuntimeLimits::default();
    assert_eq!(limits.idle_timeout_secs, defaults.idle_timeout_secs);
    assert_eq!(limits.max_session_secs, defaults.max_session_secs);
}

#[test]
fn test_origin_policy_no_header_allowed() {
    let policy = OriginPolicy::loopback_only();
    assert!(matches!(
        policy.evaluate(None),
        OriginVerdict::AllowedNoEcho
    ));
}

#[test]
fn test_origin_policy_null_origin_denied() {
    let policy = OriginPolicy::loopback_only();
    for origin in ["null", "NULL"] {
        assert!(matches!(
            policy.evaluate(Some(origin)),
            OriginVerdict::Denied
        ));
    }
}

#[test]
fn test_pool_checkout_timeout_matches_after_reload() {
    let file = tempfile::NamedTempFile::new().unwrap();
    for (configured, expected, retry_ms) in [(0, 1, 1000), (1, 1, 1000), (17, 17, 17000)] {
        let text = format!("pool_checkout_timeout_secs = {configured}");
        std::fs::write(file.path(), &text).unwrap();
        let mut boot = load_config_file(file.path()).unwrap();
        assert_eq!(boot.pool_checkout_timeout_secs, configured);
        boot.normalize_pool_checkout_timeout();
        let reload = reload(&text, false).unwrap();
        for limits in [boot, reload] {
            assert_eq!(limits.pool_checkout_timeout_secs, expected);
            assert_eq!(pool_retry_after_secs(&limits), expected);
            assert_eq!(pool_retry_after_ms(&limits), retry_ms);
        }
    }
}

#[test]
fn test_pool_retry_after_ms_saturation() {
    for configured in [u64::from(u32::MAX), u64::MAX] {
        let mut limits = RuntimeLimits {
            pool_checkout_timeout_secs: configured,
            ..Default::default()
        };
        limits.normalize_pool_checkout_timeout();
        assert_eq!(pool_retry_after_secs(&limits), configured);
        assert_eq!(pool_retry_after_ms(&limits), u32::MAX);
    }
}

#[test]
fn test_load_config_file_not_found() {
    let result = load_config_file(std::path::Path::new("/nonexistent/config.toml"));
    let msg = result.unwrap_err().to_string();
    assert!(msg.contains("Failed to read config file"));
}

#[test]
fn test_load_config_file_bad_toml() {
    let tmp = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(tmp.path(), b"not valid toml {{{").unwrap();
    let result = load_config_file(tmp.path());
    let msg = result.unwrap_err().to_string();
    assert!(msg.contains("Failed to parse config file"));
}

#[test]
fn test_load_config_file_valid() {
    let tmp = tempfile::NamedTempFile::new().unwrap();
    let text = "idle_timeout_secs = 123\nws_frame_max_bytes = 1024\n";
    std::fs::write(tmp.path(), text).unwrap();
    let limits = load_config_file(tmp.path()).unwrap();
    assert_eq!(limits.idle_timeout_secs, 123);
    assert_eq!(limits.ws_frame_max_bytes, 1024);
    assert_eq!(limits.max_session_secs, 3600);
}

#[test]
fn test_reload_preserves_jobs_mode_and_rejects_conflicting_limits() {
    for active in [true, false] {
        let limits = reload("idle_timeout_secs = 123", active).unwrap();
        assert_eq!(limits.jobs_enabled, active);
        assert_eq!(limits.idle_timeout_secs, 123);
        let config = format!("jobs_enabled = {active}");
        assert_eq!(reload(&config, active).unwrap().jobs_enabled, active);
        let error = reload(&config, !active).unwrap_err();
        assert!(error.to_string().contains("restart"));
    }
}

#[test]
fn test_reload_keeps_explicit_limits_and_rejects_restart_changes() {
    let file = tempfile::NamedTempFile::new().unwrap();
    let path = file.path();
    let mut active = RuntimeLimits::default();
    for cap in [1, 0] {
        active.max_audio_secs = cap;
        let fixed = LimitOverrides {
            max_audio_secs: Some(cap),
            ..Default::default()
        };
        std::fs::write(path, "max_audio_secs = 7\nidle_timeout_secs = 8").unwrap();
        let next = load_reload_config(path, &active, fixed).unwrap();
        assert_eq!((next.max_audio_secs, next.idle_timeout_secs), (cap, 8));
    }
    for key in [
        "jobs_max",
        "jobs_retry",
        "jobs_ttl_secs",
        "jobs_max_bytes",
        "body_limit_bytes",
        "shutdown_drain_secs",
    ] {
        let err = reload(&format!("{key} = 17"), false).unwrap_err();
        assert!(err.to_string().contains("restart"), "{key}");
    }
}

#[test]
fn test_public_rate_limit_validation_matches_reload() {
    let mut limits: crate::server::RuntimeLimits = crate::server::config::RuntimeLimits::default();
    limits.validate_rate_limit().unwrap();
    for (rpm, burst) in [(0, 0), (1, 0), (1, 1)] {
        limits.rate_limit_per_minute = rpm;
        limits.rate_limit_burst = burst;
        let config = format!("rate_limit_per_minute = {rpm}\nrate_limit_burst = {burst}");
        let direct = limits.validate_rate_limit();
        let reload = reload(&config, true);
        if rpm == 1 && burst == 0 {
            let expected = "--rate-limit-burst must be > 0 when --rate-limit-per-minute is enabled";
            assert_eq!(direct.unwrap_err().to_string(), expected);
            assert_eq!(reload.unwrap_err().to_string(), expected);
        } else {
            direct.unwrap();
            let loaded = reload.unwrap();
            assert_eq!(
                (loaded.rate_limit_per_minute, loaded.rate_limit_burst),
                (rpm, burst)
            );
        }
    }
}

#[test]
fn test_server_config_local_defaults() {
    for (cfg, host, port) in [
        (ServerConfig::local(9876), "127.0.0.1", 9876),
        (ServerConfig::for_bind("::1", 0), "::1", 0),
    ] {
        assert_eq!(cfg.port, port);
        assert_eq!(cfg.host, host);
        assert!(!cfg.origin_policy.allow_any);
        assert!(cfg.origin_policy.allowed_origins.is_empty());
        assert!(!cfg.limits.jobs_enabled);
        assert!(!cfg.metrics_enabled);
        assert_eq!(cfg.metrics_listen, "127.0.0.1:9090".parse().unwrap());
        assert!(!cfg.trust_proxy);
        assert!(cfg.config_path.is_none());
        assert_eq!(cfg.batch_pool_size, 0);
    }
}
