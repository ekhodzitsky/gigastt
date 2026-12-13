//! CLI reference outputs and independent FFmpeg codepoint oracle.
use std::{fs, process::Command};

#[test]
fn test_analyze_preserves_wer_and_position_pair_order() {
    let temp = tempfile::tempdir().unwrap();
    let input = temp.path().join("report.json");
    let data = serde_json::json!({
        "samples":3,"wer":42.5,"total_errors":4,"total_words":9,"score":"pass",
        "details":[
            {"wer":50,"ref_norm":"один два","hyp_norm":"один три"},
            {"wer":0,"ref_norm":"a b","hyp_norm":"a b"},
            {"wer":100,"ref_norm":"x y","hyp_norm":"z"}
        ]
    });
    fs::write(&input, data.to_string()).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_analyze-benchmark"))
        .arg(input)
        .output()
        .unwrap();
    assert!(output.status.success());
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains("95% CI:    [N/A%, N/A%]"));
    assert!(text.contains("  Mean:   50.0%\n  Median: 50.0%"));
    let pairs = text
        .split("Top 20 error pairs (ref -> hyp):\n")
        .nth(1)
        .unwrap();
    let entries: Vec<_> = pairs.lines().collect();
    assert_eq!(entries.len(), 3);
    assert!(entries[0].contains("два"));
    assert!(entries[0].ends_with("-> три"));
    assert!(entries[1].ends_with("-> z"));
    assert!(entries[2].ends_with("-> (ins)"));
}

#[test]
fn test_ffmpeg_codepoints() {
    if Command::new("ffmpeg")
        .arg("-version")
        .output()
        .map_or(true, |result| !result.status.success())
    {
        eprintln!("FFmpeg not installed; skip optional independent oracle check");
        return;
    }
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("pcmu_codepoints_ffmpeg.pcm");
    let output = Command::new(env!("CARGO_BIN_EXE_generate-g711-reference"))
        .arg("--output")
        .arg(&path)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let bytes = fs::read(path).unwrap();
    assert_eq!(bytes.len(), 512);
    assert_eq!(i16::from_le_bytes(bytes[..2].try_into().unwrap()), -32124);
    assert_eq!(i16::from_le_bytes(bytes[510..].try_into().unwrap()), 0);
}
