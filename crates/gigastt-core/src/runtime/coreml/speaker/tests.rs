use super::*;
use crate::runtime::{RuntimeFactory, mock::MockFactory};

#[test]
fn test_reject_unmatched_speaker_source() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("wespeaker_resnet34.onnx");
    std::fs::create_dir(path.with_extension("mlmodelc"))?;
    std::fs::write(&path, b"wrong weights")?;
    let err = verified(&path, &path.with_extension("mlmodelc"))
        .err()
        .ok_or_else(|| anyhow::anyhow!("unexpected model"))?;
    assert!(err.to_string().contains(crate::model::SPEAKER_MODEL_FILE));
    assert!(err.root_cause().to_string().contains("SHA-256 mismatch"));
    let cpu = MockFactory::default().create(1)?;
    assert!(sessions(&path, 1, cpu.into()).is_none());
    Ok(())
}

#[test]
#[ignore = "requires the local static WeSpeaker export"]
fn test_static_speaker_requires_exact_frames() -> anyhow::Result<()> {
    let path = Path::new(&crate::model::default_model_dir()).join(crate::model::SPEAKER_MODEL_FILE);
    // An empty mock makes any accidental CPU fallback observable.
    let cpu = MockFactory::default().create(1)?;
    let slots = sessions(&path, 1, cpu.into()).ok_or_else(|| anyhow::anyhow!("missing export"))?;
    let input = |n| {
        Tensor::new(
            Shape::new(vec![1, n, 80]),
            TensorData::F32(vec![0.; n * 80]),
        )
    };
    assert!(slots[0].run(&[input(147)?]).is_err());
    assert_eq!(slots[0].run(&[input(148)?])?[0].shape().dims(), [1, 256]);
    Ok(())
}

#[test]
fn test_ane_requires_separate_package_and_pinned_source() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join(crate::model::SPEAKER_MODEL_FILE);
    std::fs::write(&path, b"wrong weights")?;
    std::fs::create_dir(path.with_extension("mlmodelc"))?;
    assert!(ane_package(&path).is_none());
    let package = dir.path().join("wespeaker_resnet34.ane.mlmodelc");
    std::fs::create_dir(&package)?;
    assert_eq!(ane_package(&path).as_ref(), Some(&package));
    let err = open_ane(&path, &package)
        .err()
        .ok_or_else(|| anyhow::anyhow!("unverified ANE source"))?;
    assert!(err.root_cause().to_string().contains("SHA-256 mismatch"));
    assert!(open(&path).is_none());
    Ok(())
}
