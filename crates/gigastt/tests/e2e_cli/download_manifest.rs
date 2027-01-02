//! Exercise manifest selection without network access or model weights.
use std::{fs, path::Path, process::Command};

fn download(dir: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_gigastt"));
    cmd.args(["download", "--offline", "--model-dir"])
        .arg(dir)
        .env_remove("GIGASTT_MODEL_VARIANT")
        .env_remove("GIGASTT_MODEL_FAMILY")
        .env_remove("GIGASTT_MODEL_HEAD")
        .env_remove("GIGASTT_MODEL_PRECISION")
        .env_remove("GIGASTT_TRANSCRIPT_STYLE")
        .env_remove("GIGASTT_LANGUAGE_HINT")
        .env_remove("GIGASTT_V4_MKL_RUNTIME_DIR")
        .env_remove("GIGASTT_DOWNLOAD_PROGRESS");
    #[cfg(feature = "diarization-runtime")]
    cmd.arg("--skip-diarization");
    cmd
}

fn expect_failure(cmd: &mut Command, reason: &str) {
    let output = cmd.output().unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success() && stderr.contains(reason),
        "{stderr}"
    );
}

#[test]
fn test_download_respects_manifest_and_rejects_explicit_conflicts() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    fs::write(
        dir.join("manifest.toml"),
        r#"architecture = "ml_ctc"
[files]
encoder = "x.onnx"
encoder_int8 = "x.onnx"
vocab = "x.txt"
"#,
    )
    .unwrap();
    expect_failure(&mut download(dir), "x.onnx");
    let conflict = "conflicts with manifest architecture";
    expect_failure(download(dir).args(["--model-variant", "rnnt"]), conflict);
    expect_failure(download(dir).env("GIGASTT_MODEL_VARIANT", "rnnt"), conflict);
    assert_eq!(fs::read_dir(dir).unwrap().count(), 1);
    fs::write(dir.join("x.onnx"), []).unwrap();
    fs::write(dir.join("x.txt"), []).unwrap();
    assert!(download(dir).output().unwrap().status.success());
}

#[test]
fn test_download_without_manifest_keeps_the_rnnt_default() {
    let temp = tempfile::tempdir().unwrap();
    for name in gigastt::model::ModelVariant::MlCtc.download_files() {
        fs::write(temp.path().join(name), []).unwrap();
    }
    expect_failure(&mut download(temp.path()), "v3_rnnt_encoder_int8.onnx");
}
