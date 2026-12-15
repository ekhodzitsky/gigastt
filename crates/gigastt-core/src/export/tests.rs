use super::*;

fn sample_words() -> Vec<WordInfo> {
    vec![
        WordInfo {
            word: "привет".to_string(),
            start: 0.0,
            end: 0.5,
            confidence: 0.98,
            speaker: Some(0),
        },
        WordInfo {
            word: "как".to_string(),
            start: 0.6,
            end: 0.9,
            confidence: 0.95,
            speaker: Some(0),
        },
        WordInfo {
            word: "дела".to_string(),
            start: 1.0,
            end: 1.4,
            confidence: 0.97,
            speaker: Some(1),
        },
    ]
}

fn sample_result() -> TranscribeResult {
    TranscribeResult {
        text: "привет как дела".to_string(),
        words: sample_words(),
        duration_s: 1.4,
        confidence: None,
    }
}

#[test]
fn test_to_txt() {
    let result = sample_result();
    assert_eq!(to_txt(&result), "привет как дела");
}

#[test]
fn test_to_json() {
    let result = sample_result();
    let json = to_json(&result);
    assert!(json.contains("привет как дела"));
    assert!(json.contains("\"duration\":1.4"));
}

#[test]
fn test_to_srt() {
    let words = sample_words();
    let srt = to_srt(&words, 80, 14);
    assert!(srt.contains("00:00:00,000 -->"));
    assert!(srt.contains("[SPEAKER_0] привет как"));
    assert!(srt.contains("[SPEAKER_1] дела"));
    assert!(srt.starts_with("1\n"));
}

#[test]
fn test_to_vtt() {
    let words = sample_words();
    let vtt = to_vtt(&words, 80, 14);
    assert!(vtt.starts_with("WEBVTT\n\n"));
    assert!(vtt.contains("00:00:00.000 -->"));
    assert!(vtt.contains("[SPEAKER_1] дела"));
}

#[test]
fn test_to_md() {
    let result = sample_result();
    let md = to_md(&result, true);
    assert!(md.contains("duration: 1.4"));
    assert!(md.contains("speakers: 2"));
    assert!(md.contains("привет как дела"));
    assert!(md.contains("| Word | Start | End |"));
}

#[test]
fn test_format_srt_time() {
    assert_eq!(format_srt_time(0.0), "00:00:00,000");
    assert_eq!(format_srt_time(61.123), "00:01:01,123");
    assert_eq!(format_srt_time(3661.5), "01:01:01,500");
}

#[test]
fn test_format_vtt_time() {
    assert_eq!(format_vtt_time(0.0), "00:00:00.000");
    assert_eq!(format_vtt_time(61.123), "00:01:01.123");
}

#[test]
fn test_export_format_from_str() {
    assert_eq!(ExportFormat::from_str("srt").unwrap(), ExportFormat::Srt);
    assert_eq!(ExportFormat::from_str("SRT").unwrap(), ExportFormat::Srt);
    assert_eq!(
        ExportFormat::from_str("markdown").unwrap(),
        ExportFormat::Md
    );
    assert!(ExportFormat::from_str("docx").is_err());
}

#[test]
fn test_empty_words() {
    let words: Vec<WordInfo> = Vec::new();
    assert!(to_srt(&words, 80, 14).is_empty());
    assert!(to_vtt(&words, 80, 14) == "WEBVTT\n\n");
}

#[test]
fn test_export_format_display_all_variants() {
    assert_eq!(ExportFormat::Json.to_string(), "json");
    assert_eq!(ExportFormat::Txt.to_string(), "txt");
    assert_eq!(ExportFormat::Srt.to_string(), "srt");
    assert_eq!(ExportFormat::Vtt.to_string(), "vtt");
    assert_eq!(ExportFormat::Md.to_string(), "md");
}

#[test]
fn test_export_format_content_type_all_variants() {
    assert_eq!(
        ExportFormat::Json.content_type(),
        "application/json; charset=utf-8"
    );
    assert_eq!(
        ExportFormat::Txt.content_type(),
        "text/plain; charset=utf-8"
    );
    assert_eq!(
        ExportFormat::Srt.content_type(),
        "application/x-subrip; charset=utf-8"
    );
    assert_eq!(ExportFormat::Vtt.content_type(), "text/vtt; charset=utf-8");
    assert_eq!(
        ExportFormat::Md.content_type(),
        "text/markdown; charset=utf-8"
    );
}

#[test]
fn test_export_format_extension_all_variants() {
    assert_eq!(ExportFormat::Json.extension(), "json");
    assert_eq!(ExportFormat::Txt.extension(), "txt");
    assert_eq!(ExportFormat::Srt.extension(), "srt");
    assert_eq!(ExportFormat::Vtt.extension(), "vtt");
    assert_eq!(ExportFormat::Md.extension(), "md");
}

#[test]
fn test_render_dispatches_each_format() {
    let result = sample_result();
    let opts = RenderOpts::default();

    let json = ExportFormat::Json.render(&result, &opts);
    assert_eq!(json, to_json(&result));

    let txt = ExportFormat::Txt.render(&result, &opts);
    assert_eq!(txt, "привет как дела");

    let srt = ExportFormat::Srt.render(&result, &opts);
    assert!(srt.starts_with("1\n"));

    let vtt = ExportFormat::Vtt.render(&result, &opts);
    assert!(vtt.starts_with("WEBVTT\n\n"));

    let md = ExportFormat::Md.render(&result, &opts);
    assert!(md.starts_with("---\n"));
    // Default opts disable word timestamps, so no table is emitted.
    assert!(!md.contains("| Word | Start | End |"));
}

#[test]
fn test_render_md_with_word_timestamps_opt_in() {
    let result = sample_result();
    let opts = RenderOpts {
        include_word_timestamps: true,
        ..RenderOpts::default()
    };
    let md = ExportFormat::Md.render(&result, &opts);
    assert!(md.contains("# Word timings"));
    assert!(md.contains("| Word | Start | End |"));
}

#[test]
fn test_render_opts_default_values() {
    let opts = RenderOpts::default();
    assert_eq!(opts.max_chars_per_line, 80);
    assert_eq!(opts.max_words_per_line, 14);
    assert!(!opts.include_word_timestamps);
}

#[test]
fn test_from_str_all_aliases() {
    assert_eq!(ExportFormat::from_str("json").unwrap(), ExportFormat::Json);
    assert_eq!(ExportFormat::from_str("txt").unwrap(), ExportFormat::Txt);
    assert_eq!(ExportFormat::from_str("text").unwrap(), ExportFormat::Txt);
    assert_eq!(ExportFormat::from_str("vtt").unwrap(), ExportFormat::Vtt);
    assert_eq!(ExportFormat::from_str("md").unwrap(), ExportFormat::Md);
}

#[test]
fn test_to_md_no_speakers_zero_count() {
    let result = TranscribeResult {
        text: "no speaker words".to_string(),
        words: vec![WordInfo {
            word: "no".to_string(),
            start: 0.0,
            end: 0.3,
            confidence: 0.9,
            speaker: None,
        }],
        duration_s: 0.3,
        confidence: None,
    };
    let md = to_md(&result, true);
    assert!(md.contains("speakers: 0"));
    // Speaker column renders "-" when no speaker is assigned.
    assert!(md.contains("| - |"));
}

#[test]
fn test_to_md_word_timestamps_skipped_when_empty() {
    let result = TranscribeResult {
        text: String::new(),
        words: Vec::new(),
        duration_s: 0.0,
        confidence: None,
    };
    let md = to_md(&result, true);
    // Empty word list means the appendix table is omitted entirely.
    assert!(!md.contains("# Word timings"));
    assert!(md.contains("speakers: 0"));
}

#[test]
fn test_to_md_escapes_pipe_in_word() {
    let result = TranscribeResult {
        text: "a|b".to_string(),
        words: vec![WordInfo {
            word: "a|b".to_string(),
            start: 0.0,
            end: 0.5,
            confidence: 0.91,
            speaker: Some(2),
        }],
        duration_s: 0.5,
        confidence: None,
    };
    let md = to_md(&result, true);
    // Pipe in the word must be escaped to avoid breaking the table column.
    assert!(md.contains("a\\|b"));
    assert!(md.contains("SPEAKER_2"));
    assert!(md.contains("speakers: 3"));
}

mod segments;
