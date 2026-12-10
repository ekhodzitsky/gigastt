//! The tracked CI graph must retain revision-isolated measurement requirements.
use gigastt_revision_tools::repository_root;

fn workflow() -> String {
    std::fs::read_to_string(repository_root().unwrap().join(".github/workflows/ci.yml")).unwrap()
}

fn section<'a>(text: &'a str, start: &str, end: &str) -> &'a str {
    text.split_once(start).unwrap().1.split_once(end).unwrap().0
}

#[test]
fn test_workflow_shares_only_measurements() {
    let workflow = workflow();
    let bench = section(&workflow, "\n  bench:\n", "\n  coverage-e2e:");
    assert!(bench.contains("scripts/revision-tools/Cargo.toml"));
    assert!(bench.contains("scripts/revision-tools/target/debug/compare-benchmark-revisions"));
    assert!(bench.contains("CRITERION_HOME:"));
    assert!(!bench.contains("--target-dir \"$GITHUB_WORKSPACE/target\""));
    assert!(bench.contains("--bin performance-gates -- criterion-paired"));
    assert!(bench.contains("--tokenizer-paired-dir target/tokenizer-paired"));
    assert!(bench.contains("target/criterion target/tokenizer-paired"));
    assert!(!bench.contains("--bin performance-gates -- criterion target/criterion"));
    assert!(bench.contains("RUSTUP_TOOLCHAIN: 1.100.1-x86_64-unknown-linux-gnu"));
    assert!(bench.contains("toolchain: 1.100.1"));
    assert!(bench.contains("name: tokenizer-paired-report"));
    assert!(bench.contains("path: target/tokenizer-paired/"));
}

fn assert_only_identity_guard(step: &str) {
    let conditions = step
        .lines()
        .filter_map(|line| line.trim().strip_prefix("if: "))
        .collect::<Vec<_>>();
    assert_eq!(conditions, ["steps.identity.outputs.reused != 'true'"]);
    assert!(
        !step
            .lines()
            .any(|line| line.trim_start().starts_with("continue-on-error:"))
    );
}

#[test]
fn test_measurement_and_gate_are_fail_closed() {
    let workflow = workflow();
    let bench = section(&workflow, "\n  bench:\n", "\n  coverage-e2e:");
    let compare = section(
        bench,
        "- name: Compare independently built revisions",
        "- name: Require complete measurements and reject regressions",
    );
    let gate = section(
        bench,
        "- name: Require complete measurements and reject regressions",
        "- name: Record physical performance identity",
    );
    assert!(
        compare
            .contains("args=(--base \"$BASE_SHA\" --tokenizer-paired-dir target/tokenizer-paired)")
    );
    assert!(compare.contains("if [[ \"$MEASUREMENT_PILOT\" == \"true\" ]]; then"));
    assert!(compare.contains("args+=(--tokenizer-shadow-dir target/tokenizer-shadow)"));
    assert_only_identity_guard(compare);
    assert_only_identity_guard(gate);
    let proof = section(
        bench,
        "- name: Check accepted physical performance identity",
        "- name: Build qualified measurement tools",
    );
    assert!(proof.contains("id: identity"));
    assert!(proof.contains("scripts/identity-tools/target/debug/performance-identity check bench"));
    assert!(
        !proof
            .lines()
            .any(|line| line.trim_start().starts_with("continue-on-error:")
                || line.trim_start().starts_with("if:"))
    );
    assert!(gate.contains("args=(--base \"$BASE_SHA\" --candidate \"$GITHUB_SHA\")"));
    assert!(gate.contains("MEASUREMENT_PILOT: ${{ inputs.measurement_pilot }}"));
    assert!(gate.contains("if [[ \"$MEASUREMENT_PILOT\" != \"true\" ]]; then"));
    assert!(gate.contains("args+=(--retained-only)"));
}

#[test]
fn test_candidate_checks_precede_pairs_and_retain_logs() {
    let workflow = workflow();
    let speaker = section(&workflow, "  speaker-performance:\n", "  asr-performance:");
    assert!(speaker.contains("scripts/revision-tools/target/debug/compare-speaker-revisions"));
    assert!(speaker.contains("--candidate-model-checks"));
    assert!(!speaker.contains("cargo test -p gigastt-core --release"));
    for name in [
        "speaker-performance.log",
        "speaker-resources-*.log",
        "target/speaker-revisions/",
    ] {
        assert!(speaker.contains(name));
    }
    let source = include_str!("../src/speaker/mod.rs");
    let execution = section(
        source,
        "fn execute(&self, worktrees: &Worktrees",
        "pub fn run(",
    );
    assert!(execution.find("candidate_checks").unwrap() < execution.find("measure_pairs").unwrap());
    assert!(source.contains("build::target_directory("));
    assert!(source.contains(".join(digest(self.harness))"));
    assert!(source.contains("executable_record(&artifact.path, &role.target)"));
}
