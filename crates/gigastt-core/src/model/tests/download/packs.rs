// Manifest-driven installations and isolation from the legacy downloader.
const LEGACY_MANIFEST: &str = r#"
architecture = "rnnt"
[files]
encoder = "v3_rnnt_encoder.onnx"
encoder_int8 = "v3_rnnt_encoder_int8.onnx"
decoder = "v3_rnnt_decoder.onnx"
joint = "v3_rnnt_joint.onnx"
vocab = "v3_vocab.txt"
"#;

fn legacy_files() -> impl Iterator<Item = &'static str> {
    ModelVariant::Rnnt
        .download_files()
        .into_iter()
        .chain(ModelVariant::Rnnt.prequantized_files())
}

fn stage_ctc(dir: &Path) {
    let manifest = "architecture = \"ml_ctc\"\n[files]\nencoder = \"custom.int8.onnx\"\nencoder_int8 = \"custom.int8.onnx\"\nvocab = \"custom_vocab.txt\"\n";
    std::fs::write(dir.join("manifest.toml"), manifest).unwrap();
    std::fs::write(dir.join("custom.int8.onnx"), b"custom").unwrap();
    std::fs::write(dir.join("custom_vocab.txt"), b"vocab").unwrap();
}

const FP32_FILES: [&str; 4] = [
    "encoder.fp32.onnx",
    "decoder.onnx",
    "joint.onnx",
    "vocab.txt",
];

fn write_fp32_manifest(dir: &Path, precision: &str, alternate: &str) {
    let manifest = format!(
        r#"architecture = "e2e_rnnt"
{precision}[files]
encoder = "encoder.fp32.onnx"
{alternate}decoder = "decoder.onnx"
joint = "joint.onnx"
vocab = "vocab.txt"
"#
    );
    std::fs::write(dir.join("manifest.toml"), manifest).unwrap();
}

fn stage_fp32(dir: &Path) {
    for file in FP32_FILES {
        std::fs::write(dir.join(file), b"local").unwrap();
    }
}

async fn assert_install_error(dir: &Path, requested: Option<ModelVariant>, reason: &str) {
    let err = ensure_model_variant(requested, dir.to_str().unwrap())
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains(reason),
        "expected {reason}, got {err}"
    );
}

/// A custom pack is authoritative even when standard model files also exist.
#[tokio::test]
#[cfg_attr(miri, ignore = "tokio runtime is unsupported under Miri")]
async fn test_ensure_model_variant_custom_manifest_controls_bootstrap() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    for file in ModelVariant::Rnnt.prequantized_files() {
        std::fs::write(dir.join(file), b"standard").unwrap();
    }
    stage_ctc(dir);
    assert_eq!(
        ensure_model_variant(None, dir.to_str().unwrap())
            .await
            .unwrap(),
        ModelVariant::MlCtc
    );
    // Incomplete custom packs must not silently select or download another model.
    std::fs::remove_file(dir.join("custom_vocab.txt")).unwrap();
    assert!(
        ensure_model_variant(None, dir.to_str().unwrap())
            .await
            .is_err()
    );
}

#[tokio::test]
#[cfg_attr(miri, ignore = "tokio runtime is unsupported under Miri")]
async fn test_ensure_model_variant_standalone_pack_validation() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    stage_ctc(dir);
    assert_eq!(
        ensure_model_variant(Some(ModelVariant::MlCtc), dir.to_str().unwrap())
            .await
            .unwrap(),
        ModelVariant::MlCtc
    );
    assert_install_error(dir, Some(ModelVariant::Rnnt), "conflicts").await;
    std::fs::remove_file(dir.join("custom.int8.onnx")).unwrap();
    assert_install_error(dir, None, "encoder_int8").await;
    std::fs::create_dir(dir.join("custom.int8.onnx")).unwrap();
    assert_install_error(dir, None, "file missing").await;
    std::fs::write(dir.join("manifest.toml"), "invalid manifest").unwrap();
    assert!(
        ensure_model_variant(None, dir.to_str().unwrap())
            .await
            .is_err()
    );
    assert_eq!(
        std::fs::read_dir(dir).unwrap().count(),
        3,
        "validation must not create download files"
    );
}

#[tokio::test]
#[cfg_attr(miri, ignore = "tokio runtime is unsupported under Miri")]
async fn test_ensure_model_variant_explicit_fp32_pack_without_download() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    write_fp32_manifest(dir, "precision = \"fp32\"\n", "");
    stage_fp32(dir);

    assert_eq!(
        ensure_model_variant(None, dir.to_str().unwrap())
            .await
            .unwrap(),
        ModelVariant::E2eRnnt
    );
    assert_eq!(
        ensure_model_variant(Some(ModelVariant::E2eRnnt), dir.to_str().unwrap())
            .await
            .unwrap(),
        ModelVariant::E2eRnnt
    );
    assert_eq!(std::fs::read_dir(dir).unwrap().count(), 5);
    assert!(!dir.join(ModelVariant::E2eRnnt.encoder_int8_file()).exists());
}

#[tokio::test]
#[cfg_attr(miri, ignore = "tokio runtime is unsupported under Miri")]
async fn test_ensure_model_variant_fp32_requires_explicit_valid_precision() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    stage_fp32(dir);
    for precision in ["", "precision = \"fp16\"\n"] {
        write_fp32_manifest(dir, precision, "");
        assert!(
            ensure_model_variant(None, dir.to_str().unwrap())
                .await
                .is_err()
        );
        assert_eq!(std::fs::read_dir(dir).unwrap().count(), 5);
    }
}

#[tokio::test]
#[cfg_attr(miri, ignore = "tokio runtime is unsupported under Miri")]
async fn test_ensure_model_variant_fp32_pack_errors_do_not_download_or_fallback() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    write_fp32_manifest(
        dir,
        "precision = \"fp32\"\n",
        "encoder_int8 = \"encoder.int8.onnx\"\n",
    );
    stage_fp32(dir);
    std::fs::write(dir.join("encoder.int8.onnx"), b"local").unwrap();
    assert_install_error(dir, Some(ModelVariant::Rnnt), "conflicts").await;
    for file in FP32_FILES {
        std::fs::remove_file(dir.join(file)).unwrap();
        assert!(
            ensure_model_variant(None, dir.to_str().unwrap())
                .await
                .is_err(),
            "missing {file} must fail even with an INT8 encoder present"
        );
        assert_eq!(std::fs::read_dir(dir).unwrap().count(), 5);
        std::fs::write(dir.join(file), b"local").unwrap();
    }
}

#[tokio::test]
#[cfg_attr(miri, ignore = "tokio runtime is unsupported under Miri")]
async fn test_versioned_markers_refuse_all_legacy_download_paths_without_fetch() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    // Every old path would otherwise return immediately without needing the network.
    for file in legacy_files() {
        std::fs::write(dir.join(file), b"original legacy file").unwrap();
    }

    for marker in [
        "schema_version = 1\n",
        "family = \"gigaam_v4\"\n",
        "schema_version = \"unknown\"\n",
        "schema_version = [\n",
    ] {
        std::fs::write(
            dir.join(crate::model::MANIFEST_FILE),
            format!("{marker}{LEGACY_MANIFEST}"),
        )
        .unwrap();
        for requested in [None, Some(ModelVariant::Rnnt)] {
            let dir_str = dir.to_str().unwrap();
            assert!(ensure_model_variant(requested, dir_str).await.is_err());
            assert!(ensure_fp32_model_variant(requested, dir_str).await.is_err());
            assert!(
                ensure_prequantized_model_variant(requested, dir_str)
                    .await
                    .is_err()
            );
            assert!(!dir.join(".download.lock").exists());
        }
    }
    for file in legacy_files() {
        assert_eq!(
            std::fs::read(dir.join(file)).unwrap(),
            b"original legacy file"
        );
    }
}
