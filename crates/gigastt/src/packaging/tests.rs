use super::*;

#[cfg(feature = "quantize")]
#[test]
fn test_run_quantize_refuses_versioned_pack_even_with_legacy_encoder() {
    let tmp = tempfile::tempdir().unwrap();
    let original = tmp.path().join(ModelVariant::Rnnt.encoder_file());
    let output = tmp.path().join(ModelVariant::Rnnt.encoder_int8_file());
    std::fs::write(&original, b"legacy encoder").unwrap();
    std::fs::write(&output, b"legacy int8").unwrap();
    std::fs::write(
        tmp.path().join(model::MANIFEST_FILE),
        "schema_version = 1\nfamily = \"gigaam_v4\"\n",
    )
    .unwrap();
    let err = run_quantize(
        tmp.path().display().to_string(),
        true,
        false,
        Some(ModelVariant::Rnnt),
    )
    .unwrap_err();
    assert!(format!("{err:#}").contains("versioned model packs"));
    assert_eq!(std::fs::read(output).unwrap(), b"legacy int8");
}

#[cfg(feature = "quantize")]
#[test]
fn test_run_quantize_explicit_head_overrides_directory_detection() {
    let tmp = tempfile::tempdir().unwrap();
    let rnnt = tmp.path().join("v3_rnnt_encoder_int8.onnx");
    std::fs::write(&rnnt, b"existing rnnt").unwrap();
    let error = run_quantize(
        tmp.path().display().to_string(),
        true,
        false,
        Some(ModelVariant::E2eRnnt),
    )
    .unwrap_err();
    assert!(error.to_string().contains("v3_e2e_rnnt_encoder.onnx"));
    assert_eq!(std::fs::read(rnnt).unwrap(), b"existing rnnt");
}

#[cfg(feature = "quantize")]
#[test]
fn test_run_quantize_refuses_existing_int8_without_force() {
    let tmp = tempfile::tempdir().expect("tempdir");
    std::fs::write(tmp.path().join("v3_rnnt_encoder_int8.onnx"), b"int8").unwrap();
    run_quantize(tmp.path().display().to_string(), false, false, None)
        .expect_err("existing INT8 needs explicit replacement");
    assert!(!tmp.path().join("v3_rnnt_encoder.onnx").exists());
}

#[cfg(feature = "quantize")]
#[test]
fn test_run_quantize_legacy_recipe_refuses_existing_int8_without_force() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let int8 = tmp.path().join("v3_rnnt_encoder_int8.onnx");
    std::fs::write(&int8, b"int8").unwrap();
    let err = run_quantize(tmp.path().display().to_string(), false, true, None)
        .expect_err("legacy recipe must not succeed over an existing INT8 file");
    let msg = format!("{err:#}");
    assert!(msg.contains("--force"), "unexpected error: {msg}");
    assert_eq!(std::fs::read(&int8).unwrap(), b"int8");
}

#[cfg(feature = "quantize")]
#[test]
fn test_run_quantize_errors_when_fp32_missing() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let err = run_quantize(tmp.path().display().to_string(), true, false, None)
        .expect_err("force still needs FP32");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("FP32 encoder not found"),
        "unexpected error: {msg}"
    );
}

#[test]
fn test_run_cache_gc_empty_dir_is_ok() {
    let tmp = tempfile::tempdir().expect("tempdir");
    run_cache_gc(tmp.path().display().to_string(), true, true, None).expect("empty dry-run");
    run_cache_gc(tmp.path().display().to_string(), false, false, None).expect("empty prune");
}

#[test]
fn test_run_cache_gc_prunes_explicit_optimized_cache_dir() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let model_dir = tmp.path().join("models");
    // rnnt INT8 stub so the prune has a keep-name.
    std::fs::create_dir_all(&model_dir).unwrap();
    std::fs::write(model_dir.join("v3_rnnt_encoder_int8.onnx"), b"int8").unwrap();
    let cache_dir = tmp.path().join("elsewhere");
    std::fs::create_dir_all(&cache_dir).unwrap();
    let keep = cache_dir.join(format!(
        "cb1525bced78da2c03c42fe15bf15663b584566ef6244ff91d892caa011fec1e-{}_optimized.ort",
        "a".repeat(64)
    ));
    let zombie = cache_dir.join("v3_e2e_rnnt_encoder_int8_optimized.ort");
    std::fs::write(&keep, b"keep").unwrap();
    std::fs::write(&zombie, b"zombie").unwrap();

    run_cache_gc(
        model_dir.display().to_string(),
        false,
        false,
        Some(cache_dir.display().to_string()),
    )
    .expect("prune explicit cache dir");
    assert!(keep.exists());
    assert!(!zombie.exists());
}
