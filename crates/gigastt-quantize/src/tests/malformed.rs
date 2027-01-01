use super::*;

#[test]
fn test_malformed_target_preserves_destination() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input.onnx");
    let output = dir.path().join("output.onnx");
    std::fs::write(&output, b"previous model")?;
    for (dims, missing_output, reason) in [
        (vec![32, 32], true, "missing output"),
        (vec![i64::MAX, 32], false, "invalid dimensions"),
    ] {
        let mut model = matmul_model("w", dims, MIN_ELEMENTS);
        if missing_output {
            model.graph.as_mut().context("fixture graph")?.node[0]
                .output
                .clear();
        }
        std::fs::write(&input, model.encode_to_vec())?;
        let failure = quantize_model(&input, &output)
            .err()
            .context("invalid model accepted")?;
        assert!(failure.to_string().contains(reason), "{failure}");
        assert_eq!(std::fs::read(&output)?, b"previous model");
    }
    Ok(())
}
