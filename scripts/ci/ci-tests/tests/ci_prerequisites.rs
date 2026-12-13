//! Verify bounded provisioning retries and mirror behavior with temporary mocks.
#[path = "ci_prerequisites/fixture.rs"]
mod fixture;
use gigastt_ci_tests::support;

use fixture::{
    ARCHIVE, AZURE, Options, RUNNER_MIRROR, Responses, inrelease, reachable, run_installer,
};

#[test]
fn test_empty_runner_sources_restore_cloud_init_template() {
    let template = "Types: deb\nURIs: mirror+file:/etc/apt/apt-mirrors.txt\nSuites: resolute\nComponents: main universe\n";
    let run = run_installer(Options {
        sources: Some(""),
        template: Some(template),
        ..Options::default()
    });
    run.ok();
    assert_eq!(run.sources.as_deref(), Some(template));
}

#[test]
fn test_nonempty_runner_sources_are_not_replaced() {
    let sources = "Types: deb\nURIs: https://archive.ubuntu.com/ubuntu\n";
    let run = run_installer(Options {
        sources: Some(sources),
        template: Some("Types: deb\nURIs: https://unexpected.example/ubuntu\n"),
        ..Options::default()
    });
    run.ok();
    assert_eq!(run.sources.as_deref(), Some(sources));
}

#[test]
fn test_cached_indexes_do_not_trigger_update() {
    let run = run_installer(Options::default());
    run.ok();
    assert_eq!(run.calls.len(), 1);
    support::has_all(
        &run.calls[0],
        &["--kill-after=10s 120s", "DPkg::Lock::Timeout=30"],
    );
    support::lacks(&run.calls[0], " update");
}

#[test]
fn test_missing_packages_refresh_indexes_once() {
    let run = run_installer(Options {
        fail_install: true,
        ..Options::default()
    });
    run.ok();
    assert_eq!(run.calls.len(), 3);
    assert!(run.calls[1].ends_with(" update"));
}

#[test]
fn test_failed_refresh_fails_job() {
    let run = run_installer(Options {
        fail_install: true,
        fail_update: true,
        ..Options::default()
    });
    assert_ne!(run.code, 0);
    assert_eq!(run.calls.len(), 2);
}

#[test]
fn test_archive_available_rewrites_only_known_mirror() {
    let original = format!(
        "# {RUNNER_MIRROR}https://unrelated.example/ubuntu/ priority:2\nhttps://archive.ubuntu.com/ubuntu-other/ priority:3\n{RUNNER_MIRROR}"
    );
    let expected = format!(
        "{}{ARCHIVE}/ priority:1\n",
        original.strip_suffix(RUNNER_MIRROR).unwrap()
    );
    let run = run_installer(Options {
        mirror: Some(&original),
        probes: reachable(ARCHIVE),
        ..Options::default()
    });
    run.ok();
    assert_eq!(run.calls.len(), 1);
    assert_eq!(run.mirror.as_deref(), Some(expected.as_str()));
    assert_eq!(
        run.urls(),
        [
            inrelease(ARCHIVE, "resolute"),
            inrelease(ARCHIVE, "resolute-updates")
        ]
    );
    for args in &run.probes {
        assert_probe_args(args);
    }
}

fn assert_probe_args(args: &[String]) {
    assert_eq!(args[0], "--disable");
    for flag in ["--head", "--fail"] {
        assert!(args.iter().any(|arg| arg == flag), "{flag}: {args:?}");
    }
    for (flag, value) in [
        ("--proto", "=https"),
        ("--connect-timeout", "3"),
        ("--max-time", "5"),
    ] {
        let index = args.iter().position(|arg| arg == flag).unwrap();
        assert_eq!(args[index + 1], value);
    }
    for flag in ["--location", "-L"] {
        assert!(!args.iter().any(|arg| arg == flag), "{flag}: {args:?}");
    }
}

#[test]
fn test_unavailable_archive_updates_falls_back_to_azure() {
    let mut responses = reachable(ARCHIVE);
    responses.extend(reachable(AZURE));
    responses.insert(inrelease(ARCHIVE, "resolute-updates"), (28, "000"));
    let run = run_installer(Options {
        mirror: Some(RUNNER_MIRROR),
        probes: responses,
        ..Options::default()
    });
    run.ok();
    assert_eq!(run.calls.len(), 1);
    assert_eq!(
        run.mirror.as_deref(),
        Some(format!("{AZURE}/ priority:1\n").as_str())
    );
    assert_eq!(
        run.urls(),
        [
            inrelease(ARCHIVE, "resolute"),
            inrelease(ARCHIVE, "resolute-updates"),
            inrelease(AZURE, "resolute"),
            inrelease(AZURE, "resolute-updates")
        ]
    );
}

#[test]
fn test_redirect_is_not_a_reachable_https_index() {
    let mut responses = reachable(AZURE);
    responses.insert(inrelease(ARCHIVE, "resolute"), (0, "301"));
    let old_mirror = format!("{ARCHIVE}\n");
    let run = run_installer(Options {
        mirror: Some(&old_mirror),
        probes: responses,
        ..Options::default()
    });
    run.ok();
    assert_eq!(run.mirror.as_deref(), Some(format!("{AZURE}\n").as_str()));
    assert_eq!(run.probes.len(), 3);
}

#[test]
fn test_both_unverified_try_existing_mirror_and_keep_real_apt_result() {
    for fail in [false, true] {
        let run = run_installer(Options {
            fail_install: fail,
            fail_update: fail,
            mirror: Some(RUNNER_MIRROR),
            ..Options::default()
        });
        assert_eq!(run.mirror.as_deref(), Some(RUNNER_MIRROR));
        assert_eq!(
            run.urls(),
            [inrelease(ARCHIVE, "resolute"), inrelease(AZURE, "resolute")]
        );
        support::has(&run.stderr.to_lowercase(), "keeping");
        assert_eq!(run.calls.len(), if fail { 2 } else { 1 });
        assert_eq!(run.code == 0, !fail);
    }
}

#[test]
fn test_both_updates_unavailable_keep_existing_https_without_extra_apt_retries() {
    let responses: Responses = [ARCHIVE, AZURE]
        .into_iter()
        .map(|mirror| (inrelease(mirror, "resolute"), (0, "200")))
        .collect();
    let mirror = format!("{AZURE}/ priority:1\n");
    let run = run_installer(Options {
        mirror: Some(&mirror),
        probes: responses,
        fail_install: true,
        ..Options::default()
    });
    run.ok();
    assert_eq!(run.mirror.as_deref(), Some(mirror.as_str()));
    assert_eq!(run.probes.len(), 4);
    support::has(&run.stderr.to_lowercase(), "keeping");
    assert_eq!(run.calls.len(), 3);
    assert!(run.calls[1].ends_with(" update"));
}

#[test]
fn test_fallback_selected_before_stale_index_recovery() {
    let mut responses = reachable(AZURE);
    responses.insert(inrelease(ARCHIVE, "resolute"), (0, "503"));
    let run = run_installer(Options {
        mirror: Some(RUNNER_MIRROR),
        probes: responses,
        fail_install: true,
        ..Options::default()
    });
    run.ok();
    assert_eq!(
        run.mirror.as_deref(),
        Some(format!("{AZURE}/ priority:1\n").as_str())
    );
    assert_eq!(run.probes.len(), 3);
    assert_eq!(run.calls.len(), 3);
    assert!(run.calls[1].ends_with(" update"));
    assert_eq!(run.calls[0], run.calls[2]);
}

#[test]
fn test_unrelated_mirror_or_unknown_codename_is_unchanged() {
    let unrelated = "# http://azure.archive.ubuntu.com/ubuntu\nhttps://other.example/ubuntu\n";
    for (mirror, codename) in [
        (unrelated, "resolute"),
        (RUNNER_MIRROR, ""),
        (RUNNER_MIRROR, "../bad"),
    ] {
        let run = run_installer(Options {
            mirror: Some(mirror),
            codename,
            ..Options::default()
        });
        run.ok();
        assert_eq!(run.calls.len(), 1);
        assert_eq!(run.mirror.as_deref(), Some(mirror));
        assert!(run.probes.is_empty());
    }
}

#[test]
fn test_required_tools_are_not_skipped() {
    for tool in ["protoc", "pkg-config"] {
        let run = run_installer(Options {
            fail_tool: Some(tool),
            ..Options::default()
        });
        assert_ne!(run.code, 0);
        assert_eq!(run.calls.len(), 1);
    }
}
