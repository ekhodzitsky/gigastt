//! Manual dispatch, source qualification and publication guard contracts.
#[path = "manual_workflows/apple.rs"]
mod apple;
#[path = "manual_workflows/coreml.rs"]
mod coreml;
use gigastt_ci_tests::support;

use std::{fs, path::PathBuf};
use support::{block, has_all, lacks, regex, root, workflow};

fn workflow_paths() -> Vec<PathBuf> {
    fs::read_dir(root().join(".github/workflows"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| {
            path.extension()
                .is_some_and(|ext| ext == "yml" || ext == "yaml")
        })
        .collect()
}

#[test]
fn test_all_workflows_require_explicit_dispatch() {
    let workflows = workflow_paths();
    assert!(!workflows.is_empty());
    let event = regex(r"(?m)^  ([a-z_]+):");
    for path in workflows {
        let text = fs::read_to_string(&path).unwrap();
        let header = block(&text, r"(?m)^on:\n((?:[ \t].*\n|\n|#[^\n]*\n)*)");
        let events: Vec<_> = event
            .captures_iter(header)
            .map(|cap| cap[1].to_owned())
            .collect();
        assert_eq!(events, ["workflow_dispatch"], "{}", path.display());
    }
}

#[test]
fn test_workflows_do_not_schedule_retired_macos_runners() {
    let retired =
        regex(r#"(?m)^\s*(?:-\s*)?(?:runs-on|host|os):\s*["']?macos-(?:13|14)(?:[\s"']|$|-)"#);
    for path in workflow_paths()
        .iter()
        .filter(|path| path.extension().is_some_and(|ext| ext == "yml"))
    {
        assert!(
            !retired.is_match(&fs::read_to_string(path).unwrap()),
            "{}",
            path.display()
        );
    }
}

#[test]
fn test_manual_ci_does_not_depend_on_automatic_event_payloads() {
    let ci = workflow("ci");
    lacks(&ci, "github.event.before");
    lacks(&ci, "github.event.pull_request");
    assert!(!regex(r"github.event_name\s*[!=]=\s*'(push|pull_request)'").is_match(&ci));
    has_all(&ci, &["inputs.baseline_sha", "inputs.full"]);
}

#[test]
fn test_actual_v4_container_check_is_explicit_opt_in() {
    let ci = workflow("ci");
    for name in ["v4_container", "v4_container_ctc"] {
        let option = block(&ci, &format!(r"(?m)^      {name}:\n((?:        .*\n)+)"));
        has_all(
            option,
            &["required: false", "default: false", "type: boolean"],
        );
    }
    let job = block(&ci, r"(?m)^  docker-v4-qualification:\n((?:    .*\n)+)");
    has_all(
        job,
        &[
            "if: inputs.v4_container || inputs.v4_container_ctc",
            "timeout-minutes: 60",
            "contents: read",
            "bash scripts/runtime/check-v4-container.sh --ctc-only",
            "test \"${{ inputs.v4_container }}\" = false || exit 2",
            "if [ \"${{ inputs.v4_container_ctc }}\" = true ]; then",
        ],
    );
    lacks(job, "packages: write");
    assert!(regex(r"(?m)^            bash scripts/runtime/check-v4-container.sh$").is_match(job));
}

#[test]
fn test_reviewed_pr_guard_is_invoked() {
    let publication = workflow("publication");
    has_all(
        &publication,
        &[
            "--require-reviewed-pr",
            "--bin check-publication",
            "--bin resolve-ci-baseline",
        ],
    );
}

#[test]
fn test_credentialed_steps_do_not_compile_native_tools() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    for entry in std::fs::read_dir(root.join(".github/workflows")).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|ext| ext.to_str()) != Some("yml") {
            continue;
        }
        let workflow = std::fs::read_to_string(&path).unwrap();
        for step in workflow.split("\n      - ") {
            let credentials = [
                "GH_TOKEN:",
                "MINISIGN_SECRET_KEY:",
                "MINISIGN_PASSWORD:",
                "NPM_TOKEN:",
            ];
            if credentials.iter().any(|name| step.contains(name)) {
                assert!(
                    !step.contains("cargo run ") && !step.contains("cargo build "),
                    "credentialed step compiles native tooling: {}: {}",
                    path.display(),
                    step.lines().next().unwrap_or_default()
                );
            }
        }
    }
}

fn ci_job<'a>(ci: &'a str, name: &str) -> &'a str {
    let pattern = format!(r"(?m)^  {name}:\n((?:    .*\n|\n)+)");
    block(ci, &pattern)
}

#[test]
fn test_independent_checks_start_before_status_reporting() {
    let ci = workflow("ci");
    for name in ["comparison-base", "fmt", "clippy", "unit-tests"] {
        lacks(ci_job(&ci, name), "    needs:");
    }
    for name in ["e2e-tests", "quality-gate", "coverage-e2e"] {
        let job = ci_job(&ci, name);
        lacks(job, "    needs:");
        has_all(job, &["if: inputs.full", "Cache model", "Download model"]);
    }
    for (name, dependencies) in [
        (
            "status-quick",
            "needs: [status-start, fmt, clippy, unit-tests]",
        ),
        ("status-finish", "needs: [status-start, model-smoke]"),
    ] {
        has_all(
            ci_job(&ci, name),
            &["if: always()", dependencies, "toJSON(needs)"],
        );
    }
}

#[test]
fn test_profile_caches_use_one_main_writer_per_platform() {
    let ci = workflow("ci");
    for (name, key, writer) in [
        ("unit-tests", "ci-dev", true),
        ("recognition-smoke", "ci-dev", false),
        ("e2e-tests", "ci-dev", false),
        ("build-ane", "ci-apple-dev", true),
        ("build-coreml", "ci-release", true),
        ("build-cuda", "ci-release", true),
        ("build-diarization", "ci-release", false),
        ("quality-gate", "ci-release", false),
    ] {
        let policy = if writer {
            "save-if: ${{ github.ref == 'refs/heads/main' }}"
        } else {
            "save-if: false"
        };
        has_all(
            ci_job(&ci, name),
            &[&format!("shared-key: {key}\n"), policy],
        );
    }
}

#[test]
fn test_compiler_cache_is_local_to_physical_comparisons() {
    let ci = workflow("ci");
    let wrapper = "bash scripts/ci/with-registry-cache.sh ";
    for (job, binary) in [
        ("bench", "compare-benchmark-revisions"),
        ("speaker-performance", "compare-speaker-revisions"),
        ("asr-performance", "asr-performance"),
    ] {
        let job = ci_job(&ci, job);
        assert!(job.contains(&format!("{wrapper}scripts/target/debug/{binary} ")));
        assert_eq!(job.matches(wrapper).count(), 1);
    }
    assert_eq!(ci.matches(wrapper).count(), 3);
}

#[test]
fn test_standalone_tool_checks_are_not_repeated_in_unrelated_jobs() {
    let ci = workflow("ci");
    for tool in [
        "ci/feature-tools",
        "ci/release-tools",
        "models/model-tools",
        "runtime/check-tools",
    ] {
        let command = format!("cargo test --locked --manifest-path scripts/{tool}/Cargo.toml");
        assert_eq!(ci.matches(&command).count(), 1, "{tool}");
    }
    lacks(ci_job(&ci, "hack-shards"), "cargo test --locked");
    has_all(ci_job(&ci, "hack"), &["cargo test --locked", "aggregate"]);
    for job in ["unit-tests", "benchmark-pytest"] {
        lacks(ci_job(&ci, job), "ci/release-tools/Cargo.toml");
    }
}

#[test]
fn test_benchmark_gate_requires_all_shards_of_the_same_attempt() {
    let ci = workflow("ci");
    has_all(
        ci_job(&ci, "bench"),
        &[
            r#"["decode","mel","resample","tokenizer"]"#,
            "fail-fast: false",
            "criterion-shard",
            "if-no-files-found: error",
        ],
    );
    has_all(
        ci_job(&ci, "bench-gate"),
        &[
            "name: Benchmarks (regression gate)",
            "needs: [comparison-base, bench]",
            "needs.bench.result",
            "github.run_attempt",
            "decode mel resample tokenizer",
            "cmp",
        ],
    );
    has_all(ci_job(&ci, "model-smoke"), &["needs.bench-gate.result"]);
}

#[test]
fn test_real_benchmark_gate_rejects_missing_stale_and_mixed_results() {
    let ci = workflow("ci");
    let gate = ci_job(&ci, "bench-gate");
    let script = gate.rsplit_once("run: |").unwrap().1;
    let temp = tempfile::tempdir().unwrap();
    let reports = temp.path().join("verified-benchmarks");
    let run = |pilot: bool| {
        std::process::Command::new("bash")
            .args(["-c", script])
            .env("RUNNER_TEMP", temp.path())
            .env("GITHUB_RUN_ID", "45")
            .env("GITHUB_RUN_ATTEMPT", "2")
            .env("BASE_SHA", "base")
            .env("GITHUB_SHA", "candidate")
            .env("PILOT", pilot.to_string())
            .output()
            .unwrap()
            .status
            .success()
    };
    for name in ["decode", "mel", "resample", "tokenizer"] {
        assert!(!run(false));
        let folder = reports.join(format!("verified-bench-45-2-{name}"));
        fs::create_dir_all(&folder).unwrap();
        let data = format!("{name}\nbase\ncandidate\n45\n2\n");
        fs::write(folder.join("verified"), data).unwrap();
        fs::write(folder.join("compiler"), "release: 1.100.1\n").unwrap();
    }
    assert!(run(false));
    assert!(!run(true));
    let mel = reports.join("verified-bench-45-2-mel");
    fs::write(mel.join("compiler"), "release: 1.100.2\n").unwrap();
    assert!(!run(false));
    fs::write(mel.join("compiler"), "release: 1.100.1\n").unwrap();
    fs::write(mel.join("verified"), "mel\nbase\ncandidate\n45\n1\n").unwrap();
    assert!(!run(false));
}

#[test]
fn test_registry_cache_has_one_main_writer_per_build_kind() {
    let ci = workflow("ci");
    for name in ["speaker-performance", "asr-performance", "bench"] {
        let job = ci_job(&ci, name);
        let restore = job.find("registry-restore").unwrap();
        let compare = job.find("bash scripts/ci/with-registry-cache.sh").unwrap();
        let save = job.find("registry-save").unwrap();
        assert!(restore < compare && compare < save);
    }
    let job = ci_job(&ci, "speaker-performance");
    has_all(
        job,
        &[
            "actions/cache/restore@55cc8345863c7cc4c66a329aec7e433d2d1c52a9",
            "actions/cache/save@55cc8345863c7cc4c66a329aec7e433d2d1c52a9",
            "github.ref == 'refs/heads/main'",
            "steps.registry.outputs.cache-hit != 'true'",
            "github.job != 'bench' || env.SHARD == 'tokenizer'",
            "hashFiles('Cargo.lock', 'Cargo.toml', 'crates/*/Cargo.toml', 'scripts/ci/with-registry-cache.sh')",
            "steps.registry.outputs.cache-primary-key",
        ],
    );
    let script = support::read("scripts/ci/with-registry-cache.sh");
    has_all(
        &script,
        &["/registry/src/*", "exec \"$@\"", "gigastt-registry"],
    );
}

#[test]
fn test_short_jobs_leave_capacity_for_early_performance_checks() {
    let ci = workflow("ci");
    for name in [
        "release-source",
        "runtime-isolation",
        "benchmark-pytest",
        "coverage",
        "audit",
        "deny",
        "typos",
        "docs-drift",
        "docs",
        "msrv",
        "fuzz",
        "sdk-tests",
    ] {
        let job = ci_job(&ci, name);
        has_all(job, &["needs: clippy", "if: ${{ !cancelled() }}"]);
        lacks(job, "continue-on-error: true");
    }
    for name in ["bench", "asr-performance", "speaker-performance"] {
        has_all(ci_job(&ci, name), &["needs: comparison-base"]);
    }
}

#[test]
fn test_apple_dev_runs_candle_after_ane_measurements() {
    let ci = workflow("ci");
    lacks(&ci, "  build-candle:");
    let job = ci_job(&ci, "build-ane");
    has_all(job, &["runs-on: macos-15", "needs: comparison-base"]);
    assert_eq!(job.matches("Swatinem/rust-cache@").count(), 1);
    let mut remaining = job;
    for command in [
        "cargo build -p gigastt --features ane",
        "cargo clippy -p gigastt --features ane --all-targets -- -D warnings",
        "cargo test -p gigastt-core --lib --features ane",
        "Compare affected Core ML bridge revisions",
        "Collect paired Core ML cached-load pilot evidence",
        "cargo check -p gigastt-core --no-default-features --features ane",
        "cargo build -p gigastt-core --features candle",
        "cargo clippy -p gigastt-core --features candle -- -D warnings",
        "cargo test -p gigastt-core --features candle --lib",
    ] {
        remaining = remaining.split_once(&format!("{command}\n")).unwrap().1;
    }
}

#[test]
fn test_candle_diagnostics_survive_ane_failure_without_hiding_it() {
    let ci = workflow("ci");
    let job = ci_job(&ci, "build-ane");
    lacks(job, "continue-on-error");
    let setup = job.split_once("id: apple-setup").unwrap().1;
    let candle: Vec<_> = setup
        .split("\n      - ")
        .filter(|step| step.contains("--features candle"))
        .collect();
    assert_eq!(candle.len(), 3);
    for step in candle {
        support::has(
            step,
            "if: ${{ !cancelled() && steps.apple-setup.outcome == 'success' }}",
        );
    }
}
