//! CLI stdout failures and cache maintenance reports.
use std::process::Command;

#[ignore = "requires a local speech model"]
#[test]
fn test_offline_missing_punctuation_and_vad_warn_once_each() {
    let tmp = tempfile::tempdir().unwrap();
    let missing = tmp.path().join("missing");
    let out = Command::new(super::bin())
        .args(["--offline", "transcribe", super::FIXTURE, "--model-dir"])
        .arg(super::common::model_dir())
        .args(["--punctuation", "on", "--punct-model-dir"])
        .arg(&missing)
        .args(["--vad", "--vad-model-dir"])
        .arg(&missing)
        .env_remove("GIGASTT_OUTPUT")
        .output()
        .unwrap();
    let log = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success() && !out.stdout.is_empty(), "{log}");
    assert_eq!(log.matches("Punctuation model").count(), 1, "{log}");
    assert_eq!(log.matches("VAD model unavailable").count(), 1, "{log}");
    assert!(!log.contains("downloading") && !missing.exists(), "{log}");
}

pub(super) fn expect_closed_stdout_error(mut cmd: Command) {
    let (reader, writer) = std::io::pipe().unwrap();
    drop(reader);
    let out = cmd.stdout(writer).output().unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{stderr}");
    assert!(stderr.contains("failed to write stdout"), "{stderr}");
    assert!(!stderr.contains("panicked"), "{stderr}");
}

#[test]
fn test_cache_gc_dry_run_reports_changes_and_handles_closed_stdout() {
    let models = tempfile::tempdir().unwrap();
    let cache = tempfile::tempdir().unwrap();
    let stale = cache.path().join("v3_e2e_rnnt_encoder_int8_optimized.ort");
    std::fs::write(models.path().join("v3_rnnt_encoder_int8.onnx"), b"int8").unwrap();
    std::fs::write(&stale, b"stale").unwrap();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_gigastt"));
    cmd.args(["cache-gc", "--dry-run", "--dedupe", "--log-level", "error"])
        .arg("--model-dir")
        .arg(models.path())
        .arg("--optimized-cache-dir")
        .arg(cache.path());
    let out = cmd.output().unwrap();
    assert!(out.status.success(), "{out:?}");
    let expected = format!(
        "optimized_cache: kept 0 graph(s), removed 1 (would free 0.0 MiB)\n  - {}\n\
         coreml_cache: kept none, removed 0 stale (would free 0.0 MiB)\n\
         dedupe: 0 group(s), 0 hardlink(s), would free 0.0 MiB\n",
        stale.display()
    );
    assert_eq!(String::from_utf8(out.stdout).unwrap(), expected);
    expect_closed_stdout_error(cmd);
    assert_eq!(std::fs::read(stale).unwrap(), b"stale");
}

#[cfg(v4_inference)]
#[test]
fn test_v4_output_rejects_input_before_model_setup() {
    let args = "transcribe output.txt --output output.txt --model-family gigaam_v4 \
                --model-head rnnt --model-precision fp32 --transcript-style raw --v4-mkl-runtime-dir mkl";
    let args: Vec<_> = args.split_whitespace().collect();
    super::assert_preflight_error(&args, 1, &["--output output.txt points to the input audio"]);
}
