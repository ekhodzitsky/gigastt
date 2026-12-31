use super::*;

#[test]
fn test_gigaam_vad_rejects_missing_wrong_and_symlink_graph() {
    let d = tempfile::tempdir().unwrap();
    let path = d.path().join("vad.onnx");
    assert!(VerifiedGigaamVadGraph::read(&path).is_err());
    std::fs::write(&path, b"unqualified").unwrap();
    assert!(VerifiedGigaamVadGraph::read(&path).is_err());
    let same_size = d.path().join("same-size.onnx");
    std::fs::File::create(&same_size)
        .unwrap()
        .set_len(BYTES)
        .unwrap();
    assert!(VerifiedGigaamVadGraph::read(&same_size).is_err());
    let link = d.path().join("link.onnx");
    std::os::unix::fs::symlink(&same_size, &link).unwrap();
    assert!(VerifiedGigaamVadGraph::read(&link).is_err());
}
