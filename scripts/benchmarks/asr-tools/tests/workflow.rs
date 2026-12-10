//! The ASR gate remains required for model-smoke and release authorization.

use gigastt_asr_tools::repository_root;
use std::fs;

#[test]
fn test_ci_and_release_require_comparison() {
    let root = repository_root().unwrap();
    let workflow = fs::read_to_string(root.join(".github/workflows/ci.yml")).unwrap();
    let provision = workflow
        .split_once("      - name: Provision both pinned ASR heads\n")
        .unwrap()
        .1
        .split("\n      - name:")
        .next()
        .unwrap();
    assert!(provision.contains("--provision-models \"$HOME/.gigastt/asr-performance-models\""));
    let smoke = workflow
        .split_once("  model-smoke:")
        .unwrap()
        .1
        .split("\n  e2e-tests:")
        .next()
        .unwrap();
    assert!(smoke.contains("asr-performance"));
    assert!(smoke.contains("ASR_RESULT: ${{ needs.asr-performance.result }}"));
    assert!(smoke.contains("test \"$ASR_RESULT\" = success"));
    assert!(
        fs::read_to_string(root.join("scripts/benchmarks/performance-tools/src/release.rs"))
            .unwrap()
            .contains("ASR performance")
    );
}
