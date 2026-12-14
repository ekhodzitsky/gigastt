//! Required Core ML status must participate in the Model smoke fail-closed gate.
use std::{collections::BTreeSet, path::PathBuf, process::Command};

fn workflow() -> String {
    // Override is used only for isolated pre-integration tool tests.
    let root = std::env::var_os("GIGASTT_OBJC_TEST_WORKFLOW_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| gigastt_objc_tools::repository_root().unwrap());
    std::fs::read_to_string(root.join(".github/workflows/ci.yml")).unwrap()
}

fn job(workflow: &str, name: &str) -> String {
    let marker = format!("  {name}:\n");
    workflow
        .split_once(&marker)
        .unwrap()
        .1
        .lines()
        .take_while(|line| {
            !(line.starts_with("  ") && !line.starts_with("    ") && line.ends_with(':'))
        })
        .collect::<Vec<_>>()
        .join("\n")
}

const DEPENDENCIES: [(&str, &str); 5] = [
    ("BENCH_RESULT", "bench-gate"),
    ("SPEAKER_RESULT", "speaker-performance"),
    ("ASR_RESULT", "asr-performance"),
    ("OBJC_RESULT", "build-ane"),
    ("SMOKE_RESULT", "recognition-smoke"),
];

#[test]
fn test_ci_runner_supports_pinned_model() {
    assert!(job(&workflow(), "build-ane").contains("runs-on: macos-15"));
}

#[test]
fn test_every_required_failure_blocks_model_smoke() {
    let gate = job(&workflow(), "model-smoke");
    let run = gate
        .lines()
        .find_map(|line| line.trim_start().strip_prefix("run: "))
        .unwrap();
    for (variable, _) in DEPENDENCIES {
        for result in [
            Some("failure"),
            Some("cancelled"),
            Some("skipped"),
            Some(""),
            Some("success"),
            None,
        ] {
            let mut command = Command::new("bash");
            command.args(["-c", run]);
            for (name, _) in DEPENDENCIES {
                command.env(name, "success");
            }
            if let Some(result) = result {
                command.env(variable, result);
            } else {
                command.env_remove(variable);
            }
            let output = command.output().unwrap();
            assert_eq!(
                output.status.success(),
                result == Some("success"),
                "{variable} {result:?}"
            );
        }
    }
}

#[test]
fn test_exact_model_smoke_dependencies_and_original_recognition_probes() {
    let workflow = workflow();
    let gate = job(&workflow, "model-smoke");
    let needs = gate
        .lines()
        .find_map(|line| line.trim_start().strip_prefix("needs: ["))
        .unwrap()
        .strip_suffix(']')
        .unwrap();
    assert_eq!(
        needs.split(", ").collect::<BTreeSet<_>>(),
        DEPENDENCIES.into_iter().map(|(_, job)| job).collect()
    );
    for (variable, upstream) in DEPENDENCIES {
        assert!(gate.contains(&format!("{variable}: ${{{{ needs.{upstream}.result }}}}")));
    }
    let smoke = job(&workflow, "recognition-smoke");
    assert!(smoke.lines().any(|line| line == "    needs: status-start"));
    assert!(smoke.contains("test_golos_00_int8_encoder_near_author_fp32"));
    assert!(smoke.contains("test_ws_commit_policies_preserve_legacy_text_through_window_slides"));
    assert!(gate.contains("    if: always()"));
}
