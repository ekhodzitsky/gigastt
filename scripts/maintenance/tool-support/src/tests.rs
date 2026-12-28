use super::{digest, file_digest};

#[test]
fn test_file_and_memory_match_reference_digests() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let path = temp.path().join("input");
    assert!(file_digest(&path).is_err());
    for (size, expected) in [
        (
            0,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        ),
        (
            65537,
            "008ffc88d3c96a9f307524eb361e47c5222a887fc45fa0c1fb8d429c5c23b430",
        ),
    ] {
        let bytes = vec![b'a'; size];
        std::fs::write(&path, &bytes)?;
        assert_eq!(digest(&bytes), expected);
        assert_eq!(file_digest(&path)?, expected);
    }
    Ok(())
}
