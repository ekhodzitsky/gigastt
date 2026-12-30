// Complete and partial installations are resolved without HTTP requests.

fn stage_int8(dir: &Path, variant: ModelVariant) {
    for file in variant.prequantized_files() {
        std::fs::write(dir.join(file), b"stub").unwrap();
    }
}

#[cfg(feature = "net")]
#[test]
fn test_punct_files_checksums_are_pinned() {
    // Three files, each with a 64-char lowercase hex digest — no truncation
    // or placeholder slipping into a release.
    assert_eq!(PUNCT_FILES.len(), 3);
    for (file, sum) in PUNCT_FILES {
        assert_checksum(file, sum);
    }
}

/// `ensure_punct_model` short-circuits (no network, no `.partial`) when all
/// three files are already present.
#[cfg(feature = "net")]
#[tokio::test]
#[cfg_attr(miri, ignore = "tokio runtime is unsupported under Miri")]
async fn test_ensure_punct_model_present_no_download() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dir = tmp.path();
    for (file, _) in PUNCT_FILES {
        std::fs::write(dir.join(file), b"stub").unwrap();
    }

    ensure_punct_model(dir.to_str().unwrap())
        .await
        .expect("present model must short-circuit");

    assert_no_partials(dir);
    for (file, _) in PUNCT_FILES {
        assert_eq!(std::fs::read(dir.join(file)).unwrap(), b"stub");
    }
}

/// Verify that `ensure_model(None, dir)` with a complete E2eRnnt **INT8**
/// install does NOT create any `.partial` files (no download triggered).
#[cfg(feature = "net")]
#[tokio::test]
#[cfg_attr(miri, ignore = "tokio runtime is unsupported under Miri")]
async fn test_ensure_model_none_respects_existing_e2e_install() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dir = tmp.path();

    // Stage a full E2eRnnt prequantized INT8 set (stub bytes, no real ONNX).
    stage_int8(dir, ModelVariant::E2eRnnt);

    // ensure_model_variant with None must return E2eRnnt without downloading.
    let variant = ensure_model_variant(None, dir.to_str().unwrap())
        .await
        .expect("ensure_model_variant should succeed");

    assert_eq!(
        variant,
        ModelVariant::E2eRnnt,
        "must use the installed E2eRnnt"
    );

    // No .partial files must have been created.
    assert_no_partials(dir);

    // Files must be untouched (still stub bytes).
    for f in ModelVariant::E2eRnnt.prequantized_files() {
        assert_eq!(
            std::fs::read(dir.join(f)).unwrap(),
            b"stub",
            "{f} must be unchanged"
        );
    }
}

/// FP32-only E2eRnnt is not usable: ensure falls through to default Rnnt
/// download path would run if the network were hit — we only assert the
/// presence filter rejects FP32-only (no Use short-circuit).
#[test]
fn test_fp32_only_e2e_is_not_usable() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dir = tmp.path();
    for f in ModelVariant::E2eRnnt.download_files() {
        std::fs::write(dir.join(f), b"stub").unwrap();
    }
    assert!(
        is_model_present(ModelVariant::E2eRnnt, dir),
        "FP32 download set is complete"
    );
    assert!(
        !is_usable_present(ModelVariant::E2eRnnt, dir),
        "FP32-only must not count as a usable install"
    );
    let existing = ModelVariant::detect_in_dir(dir).filter(|&v| is_usable_present(v, dir));
    assert_eq!(existing, None, "detect+usable filter must ignore FP32-only");
}

/// The legacy public `ensure_model(dir)` wrapper delegates to
/// `ensure_model_variant(None, dir)`: with a complete INT8 install already
/// on disk it must succeed without touching the network (no `.partial` files).
#[cfg(feature = "net")]
#[tokio::test]
#[cfg_attr(miri, ignore = "tokio runtime is unsupported under Miri")]
async fn test_ensure_model_wrapper_uses_existing_install() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dir = tmp.path();

    // Stage a complete default (Rnnt) prequantized INT8 set.
    stage_int8(dir, ModelVariant::Rnnt);

    ensure_model(dir.to_str().unwrap())
        .await
        .expect("ensure_model must succeed against an existing install");

    assert_no_partials(dir);
}

/// `ensure_model_variant(Some(Rnnt), dir)` against a matching INT8 install
/// is the `VariantAction::Use` branch: returns Rnnt with no download.
#[cfg(feature = "net")]
#[tokio::test]
#[cfg_attr(miri, ignore = "tokio runtime is unsupported under Miri")]
async fn test_ensure_model_variant_explicit_match_uses_existing() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dir = tmp.path();

    stage_int8(dir, ModelVariant::Rnnt);

    let variant = ensure_model_variant(Some(ModelVariant::Rnnt), dir.to_str().unwrap())
        .await
        .expect("explicit matching variant must short-circuit");
    assert_eq!(variant, ModelVariant::Rnnt);

    assert_no_partials(dir);
}

/// `ensure_vad_model` short-circuits (no network, no `.partial`) when the
/// Silero ONNX file is already present in the VAD directory.
#[cfg(feature = "net")]
#[tokio::test]
#[cfg_attr(miri, ignore = "tokio runtime is unsupported under Miri")]
async fn test_ensure_vad_model_present_no_download() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dir = tmp.path();
    std::fs::write(dir.join(crate::vad::VAD_MODEL_FILE), b"stub vad").unwrap();

    ensure_vad_model(dir.to_str().unwrap())
        .await
        .expect("present VAD model must short-circuit");

    assert_no_partials(dir);
    assert_eq!(
        std::fs::read(dir.join(crate::vad::VAD_MODEL_FILE)).unwrap(),
        b"stub vad",
        "existing VAD model must be left untouched"
    );
}

/// `default_punct_model_dir` and `default_vad_model_dir` are siblings of the
/// main model dir under `.gigastt/models`, with the expected leaf names.
#[test]
fn test_default_punct_and_vad_dirs_are_model_siblings() {
    let punct = default_punct_model_dir();
    let vad = default_vad_model_dir();
    assert!(
        punct.contains(".gigastt") && punct.ends_with("punct"),
        "punct dir should be under .gigastt and end with 'punct', got: {punct}"
    );
    assert!(
        vad.contains(".gigastt") && vad.ends_with("vad"),
        "vad dir should be under .gigastt and end with 'vad', got: {vad}"
    );
}

/// `VAD_MODEL_SHA256` is a 64-char lowercase hex digest (no truncation or
/// placeholder slipping into a release).
#[cfg(feature = "net")]
#[test]
fn test_vad_model_sha256_shape() {
    assert_checksum("VAD model", VAD_MODEL_SHA256);
}

/// `ensure_model_variant` tolerates a deep, freshly-created model directory:
/// a complete Rnnt **INT8** set pre-staged under a nested path is detected
/// and used as-is (early `Use(...)` return) without any network access.
#[cfg(feature = "net")]
#[tokio::test]
#[cfg_attr(miri, ignore = "tokio runtime is unsupported under Miri")]
async fn test_ensure_model_variant_uses_complete_set_in_nested_path() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let nested = tmp.path().join("a").join("b").join("models");
    std::fs::create_dir_all(&nested).unwrap();
    stage_int8(&nested, ModelVariant::Rnnt);

    let variant = ensure_model_variant(None, nested.to_str().unwrap())
        .await
        .expect("nested complete install must be used as-is");
    assert_eq!(variant, ModelVariant::Rnnt);
}

// ── pre-quantized bundle ────────────────────────────────────────────────

#[test]
fn test_prequantized_files_mapping() {
    assert_eq!(
        ModelVariant::Rnnt.prequantized_files(),
        [
            "v3_rnnt_encoder_int8.onnx",
            "v3_rnnt_decoder.onnx",
            "v3_rnnt_joint.onnx",
            "v3_vocab.txt",
        ]
    );
    assert_eq!(
        ModelVariant::E2eRnnt.prequantized_files(),
        [
            "v3_e2e_rnnt_encoder_int8.onnx",
            "v3_e2e_rnnt_decoder.onnx",
            "v3_e2e_rnnt_joint.onnx",
            "v3_e2e_rnnt_vocab.txt",
        ]
    );
    // CTC is encoder-only: pre-quantized set is just the INT8 encoder + vocab.
    assert_eq!(
        ModelVariant::MlCtc.prequantized_files(),
        ["multilingual_ctc.int8.onnx", "multilingual_vocab.txt"]
    );
    assert_eq!(
        ModelVariant::MlCtcLarge.prequantized_files(),
        ["multilingual_large_ctc.int8.onnx", "multilingual_vocab.txt"]
    );
}

#[test]
fn test_encoder_int8_checksums_are_pinned() {
    for variant in [
        ModelVariant::Rnnt,
        ModelVariant::E2eRnnt,
        ModelVariant::MlCtc,
        ModelVariant::MlCtcLarge,
    ] {
        let sum = variant.encoder_int8_checksum();
        assert_checksum(&format!("{variant:?} INT8"), sum);
    }
}

#[test]
fn test_prequantized_checksum_int8_encoder_and_reuses_fp32_for_rest() {
    let v = ModelVariant::Rnnt;
    // Encoder → the INT8-specific checksum.
    assert_eq!(
        v.prequantized_checksum(v.encoder_int8_file()),
        Some(v.encoder_int8_checksum())
    );
    // Decoder/joiner/vocab → the same pins as the FP32 download set.
    for f in [v.decoder_file(), v.joint_file(), v.vocab_file()] {
        assert_eq!(v.prequantized_checksum(f), v.checksum(f));
        assert!(v.prequantized_checksum(f).is_some(), "{f} must be pinned");
    }
}

#[test]
fn test_is_prequantized_present() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dir = tmp.path();
    assert!(!is_prequantized_present(ModelVariant::Rnnt, dir));
    for f in ModelVariant::Rnnt.prequantized_files() {
        std::fs::write(dir.join(f), b"x").unwrap();
    }
    assert!(is_prequantized_present(ModelVariant::Rnnt, dir));
    // The FP32 set is absent (no FP32 encoder), yet the prequantized set is
    // complete — the two presence checks are independent.
    assert!(!is_model_present(ModelVariant::Rnnt, dir));
}

/// Regression: an INT8-only (prequantized) tree must count as a usable
/// install for ensure/bootstrap — same filter as `ensure_model_variant`.
/// Without `is_usable_present`, serve would re-download the ~844 MB FP32 set.
#[test]
fn test_ensure_filter_accepts_prequantized_only_dir() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dir = tmp.path();
    stage_int8(dir, ModelVariant::Rnnt);
    assert_eq!(
        ModelVariant::detect_in_dir(dir),
        Some(ModelVariant::Rnnt),
        "encoder_int8 alone is enough for detect_in_dir"
    );
    assert!(
        is_prequantized_present(ModelVariant::Rnnt, dir),
        "prequantized set is complete"
    );
    assert!(
        !is_model_present(ModelVariant::Rnnt, dir),
        "FP32 download set must still be absent"
    );
    assert!(
        is_usable_present(ModelVariant::Rnnt, dir),
        "INT8-only set is usable without FP32"
    );
    // Same filter as ensure_model_variant:
    let existing = ModelVariant::detect_in_dir(dir).filter(|&v| is_usable_present(v, dir));
    assert_eq!(
        existing,
        Some(ModelVariant::Rnnt),
        "ensure treats prequantized-only as present"
    );
    assert_eq!(
        resolve_variant(None, existing),
        VariantAction::Use(ModelVariant::Rnnt),
        "usable existing → no download"
    );
}

/// `ensure_model_variant` short-circuits (no network, no `.partial`) when
/// only the pre-quantized INT8 set is on disk.
#[cfg(feature = "net")]
#[tokio::test]
#[cfg_attr(miri, ignore = "tokio runtime is unsupported under Miri")]
async fn test_ensure_model_variant_accepts_prequantized_only() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dir = tmp.path();
    stage_int8(dir, ModelVariant::Rnnt);

    let variant = ensure_model_variant(None, dir.to_str().unwrap())
        .await
        .expect("prequantized-only dir must short-circuit without download");
    assert_eq!(variant, ModelVariant::Rnnt);

    assert_no_partials(dir);
    // Still no FP32 encoder on disk.
    assert!(!dir.join(ModelVariant::Rnnt.encoder_file()).exists());
}

/// `ensure_prequantized_model_variant` short-circuits (no network, no
/// `.partial`) when the pre-quantized set is already present.
#[cfg(feature = "net")]
#[tokio::test]
#[cfg_attr(miri, ignore = "tokio runtime is unsupported under Miri")]
async fn test_ensure_prequantized_present_no_download() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let dir = tmp.path();
    stage_int8(dir, ModelVariant::Rnnt);

    let variant = ensure_prequantized_model_variant(None, dir.to_str().unwrap())
        .await
        .expect("present prequantized set must short-circuit");
    assert_eq!(variant, ModelVariant::Rnnt);

    assert_no_partials(dir);
}
