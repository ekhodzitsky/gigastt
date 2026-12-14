//! Keep build caches scoped to the workspace and profile that consume them.
use super::{ci_job, has_all, support, workflow};

#[test]
fn test_profile_caches_use_one_main_writer_per_platform() {
    let ci = workflow("ci");
    for (name, key, writer) in [
        ("unit-tests", "ci-dev", true),
        ("recognition-smoke", "ci-dev", false),
        ("e2e-tests", "ci-dev", false),
        ("build-ane", "ci-dev", true),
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
fn test_comparisons_cache_tool_dependencies_before_building() {
    let ci = workflow("ci");
    for name in ["speaker-performance", "asr-performance", "bench"] {
        let job = ci_job(&ci, name);
        let (before, after) = job.split_once("workspaces: scripts\n").unwrap();
        assert!(!before.contains("cargo test "));
        assert!(!before.contains("cargo build "));
        let policy = if name == "asr-performance" {
            "save-if: ${{ github.ref == 'refs/heads/main' && matrix.head == 'rnnt' }}"
        } else {
            "save-if: false"
        };
        has_all(
            after,
            &[
                "shared-key: ci-perf-tools",
                policy,
                "GIGASTT_CI_BUILD_TARGETS: \"1\"",
            ],
        );
    }
}
