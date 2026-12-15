//! Caption and transcript boundaries across output formats.
use super::*;
#[test]
fn test_srt_speaker_change_breaks_cue_with_label() {
    // Two speakers force a cue break; each cue carries its speaker label.
    let words = sample_words();
    let cues = build_cues(&words, 80, 14);
    assert_eq!(cues.len(), 2);
    assert!(cues[0].text.starts_with("[SPEAKER_0]"));
    assert!(cues[1].text.starts_with("[SPEAKER_1]"));
    assert!(cues[1].text.contains("дела"));
}

#[test]
fn test_line_breaking() {
    let words: Vec<WordInfo> = (0..20)
        .map(|i| WordInfo {
            word: format!("word{i}"),
            start: i as f64,
            end: i as f64 + 0.4,
            confidence: 0.9,
            speaker: None,
        })
        .collect();
    let srt = to_srt(&words, 40, 5);
    let cue_count = srt.trim().split("\n\n").count();
    // 20 words / 5 per line = 4 cues, but exact count depends on chars.
    assert!(cue_count >= 2);
}

#[test]
fn test_to_segments_shares_cue_boundaries() {
    // Two speakers force a cue break, so segments mirror the SRT cues:
    // one per speaker, with matching spans and per-segment word membership.
    let words = sample_words();
    let segments = to_segments(&words, 80, 14);
    assert_eq!(segments.len(), 2);

    assert_eq!(segments[0].start, 0.0);
    assert_eq!(segments[0].end, 0.9);
    assert!(segments[0].text.starts_with("[SPEAKER_0] привет"));
    assert_eq!(segments[0].words.len(), 2);
    assert_eq!(segments[0].words[0].word, "привет");
    assert_eq!(segments[0].words[1].word, "как");

    assert_eq!(segments[1].start, 1.0);
    assert_eq!(segments[1].end, 1.4);
    assert!(segments[1].text.contains("дела"));
    assert_eq!(segments[1].words.len(), 1);
    assert_eq!(segments[1].words[0].word, "дела");
}

#[test]
fn test_to_segments_word_cap_splits() {
    // A tight per-line cap groups the 20 words into multiple segments whose
    // spans and word membership line up with the flat list order.
    let words: Vec<WordInfo> = (0..20)
        .map(|i| WordInfo {
            word: format!("word{i}"),
            start: i as f64,
            end: i as f64 + 0.4,
            confidence: 0.9,
            speaker: None,
        })
        .collect();
    let segments = to_segments(&words, 0, 5);
    assert_eq!(segments.len(), 4);
    // Every word is accounted for exactly once, in order.
    let total: usize = segments.iter().map(|s| s.words.len()).sum();
    assert_eq!(total, 20);
    assert_eq!(segments[0].words[0].word, "word0");
    assert_eq!(segments[0].start, 0.0);
    assert_eq!(segments[0].end, 4.4);
    assert_eq!(segments[3].words.last().unwrap().word, "word19");
}

#[test]
fn test_to_segments_empty() {
    let words: Vec<WordInfo> = Vec::new();
    assert!(to_segments(&words, 80, 14).is_empty());
}

#[test]
fn test_to_segments_serializes_with_words() {
    let words = sample_words();
    let segments = to_segments(&words, 80, 14);
    let json = serde_json::to_value(&segments).unwrap();
    assert_eq!(json[0]["start"], 0.0);
    assert_eq!(json[0]["end"], 0.9);
    assert_eq!(json[0]["words"][0]["word"], "привет");
    // Speaker is carried through (skip_serializing_if only drops None).
    assert_eq!(json[0]["words"][0]["speaker"], 0);
}

#[test]
fn test_to_md_segments_emits_headers() {
    let result = sample_result();
    let md = to_md_segments(&result, 80, 14);
    // Frontmatter is preserved; the flat "# Transcript" blob is replaced by
    // per-segment "### [mm:ss]" headers.
    assert!(md.starts_with("---\n"));
    assert!(md.contains("duration: 1.4"));
    assert!(md.contains("speakers: 2"));
    assert!(md.contains("### [00:00]\n"));
    assert!(md.contains("### [00:01]\n"));
    assert!(md.contains("[SPEAKER_0] привет как"));
    assert!(md.contains("дела"));
    assert!(!md.contains("# Transcript"));
}

#[test]
fn test_to_md_segments_empty_words() {
    let result = TranscribeResult {
        text: String::new(),
        words: Vec::new(),
        duration_s: 0.0,
        confidence: None,
    };
    let md = to_md_segments(&result, 80, 14);
    // No words means no section headers, but the frontmatter still renders.
    assert!(md.starts_with("---\n"));
    assert!(md.contains("speakers: 0"));
    assert!(!md.contains("### ["));
}

#[test]
fn test_format_timestamp_hms() {
    // Under a minute, exactly a minute-plus, and past an hour widen as needed.
    assert_eq!(format_timestamp_hms(0.0), "00:00");
    assert_eq!(format_timestamp_hms(65.0), "01:05");
    assert_eq!(format_timestamp_hms(3661.0), "01:01:01");
    // Rounds to the nearest second; negatives clamp to zero.
    assert_eq!(format_timestamp_hms(59.6), "01:00");
    assert_eq!(format_timestamp_hms(-5.0), "00:00");
}

#[test]
fn test_md_segments_and_srt_agree_on_boundaries() {
    // The whole point of routing both through build_cues: the segment count
    // matches the SRT cue count for the same caps.
    let words: Vec<WordInfo> = (0..20)
        .map(|i| WordInfo {
            word: format!("word{i}"),
            start: i as f64,
            end: i as f64 + 0.4,
            confidence: 0.9,
            speaker: None,
        })
        .collect();
    let segments = to_segments(&words, 0, 5);
    let srt = to_srt(&words, 0, 5);
    let srt_cues = srt.matches("-->").count();
    assert_eq!(segments.len(), srt_cues);
}

// -----------------------------------------------------------------------
// Natural-boundary transcript segmenter (`to_transcript_segments`)
// -----------------------------------------------------------------------

#[test]
fn test_to_transcript_segments_empty() {
    let words: Vec<WordInfo> = Vec::new();
    let segments = to_transcript_segments(&words);
    assert!(segments.is_empty());
}

#[test]
fn test_to_transcript_segments_single_word() {
    let words = vec![WordInfo::new("привет", 0.0, 0.5, 0.98, None)];
    let segments = to_transcript_segments(&words);
    assert_eq!(segments.len(), 1);
    assert_eq!(segments[0].start, 0.0);
    assert_eq!(segments[0].end, 0.5);
    assert_eq!(segments[0].text, "привет");
    assert_eq!(segments[0].words.len(), 1);
    assert_eq!(segments[0].speaker, None);
}

#[test]
fn test_to_transcript_segments_split_on_pause() {
    // 1.1 s gap between the two words crosses the 0.9 s pause threshold.
    let words = vec![
        WordInfo::new("привет", 0.0, 0.5, 0.98, None),
        WordInfo::new("мир", 1.6, 2.0, 0.97, None),
    ];
    let segments = to_transcript_segments(&words);
    assert_eq!(segments.len(), 2);
    assert_eq!(segments[0].text, "привет");
    assert_eq!(segments[1].text, "мир");
}

#[test]
fn test_to_transcript_segments_split_on_punctuation() {
    // "привет." ends a sentence, so the next word starts a new segment.
    let words = vec![
        WordInfo::new("привет.", 0.0, 0.5, 0.98, None),
        WordInfo::new("мир", 0.6, 1.0, 0.97, None),
        WordInfo::new("как", 1.1, 1.5, 0.96, None),
    ];
    let segments = to_transcript_segments(&words);
    assert_eq!(segments.len(), 2);
    assert_eq!(segments[0].text, "привет.");
    assert_eq!(segments[1].text, "мир как");
}

#[test]
fn test_to_transcript_segments_split_on_speaker_change() {
    let words = vec![
        WordInfo::new("привет", 0.0, 0.5, 0.98, Some(0)),
        WordInfo::new("мир", 0.6, 1.0, 0.97, Some(1)),
    ];
    let segments = to_transcript_segments(&words);
    assert_eq!(segments.len(), 2);
    assert_eq!(segments[0].speaker, Some(0));
    assert_eq!(segments[1].speaker, Some(1));
}

#[test]
fn test_to_transcript_segments_split_on_max_duration() {
    // Generate 35 words with gaps just under the pause threshold so the
    // only reason to split is the 30 s duration cap.
    let words: Vec<WordInfo> = (0..35)
        .map(|i| {
            let start = i as f64 * 0.89;
            WordInfo::new(format!("word{i}"), start, start + 0.1, 0.95, None)
        })
        .collect();
    let segments = to_transcript_segments(&words);
    assert_eq!(segments.len(), 2);
    assert_eq!(segments[0].start, 0.0);
    // The first segment ends where the 30 s cap is crossed.
    assert!(segments[0].end <= 30.0, "first segment exceeds cap");
    assert_eq!(
        segments[1].start,
        segments[0].words.last().unwrap().end + 0.79
    );
    // Every word is accounted for exactly once.
    let total: usize = segments.iter().map(|s| s.words.len()).sum();
    assert_eq!(total, 35);
}

#[test]
fn test_to_transcript_segments_speaker_omitted_when_none() {
    let words = vec![
        WordInfo::new("привет", 0.0, 0.5, 0.98, None),
        WordInfo::new("мир", 0.6, 1.0, 0.97, None),
    ];
    let segments = to_transcript_segments(&words);
    let json = serde_json::to_value(&segments).unwrap();
    assert!(json[0].get("speaker").is_none());
}

#[test]
fn test_to_transcript_segments_speaker_present_when_diarized() {
    let words = vec![
        WordInfo::new("привет", 0.0, 0.5, 0.98, Some(0)),
        WordInfo::new("мир", 0.6, 1.0, 0.97, Some(0)),
    ];
    let segments = to_transcript_segments(&words);
    let json = serde_json::to_value(&segments).unwrap();
    assert_eq!(json[0]["speaker"], 0);
}

#[test]
fn test_caption_line_break_preserves_speaker_and_exact_subtitle_output() {
    let words = sample_words();
    assert_eq!(
        to_srt(&words, 0, 1),
        concat!(
            "1\n00:00:00,000 --> 00:00:00,500\n[SPEAKER_0] привет\n\n",
            "2\n00:00:00,600 --> 00:00:00,900\n[SPEAKER_0] как\n\n",
            "3\n00:00:01,000 --> 00:00:01,400\n[SPEAKER_1] дела\n"
        )
    );
    assert_eq!(
        to_vtt(&words, 0, 1),
        concat!(
            "WEBVTT\n\n",
            "00:00:00.000 --> 00:00:00.500\n[SPEAKER_0] привет\n\n",
            "00:00:00.600 --> 00:00:00.900\n[SPEAKER_0] как\n\n",
            "00:00:01.000 --> 00:00:01.400\n[SPEAKER_1] дела\n\n"
        )
    );
}

#[test]
fn test_caption_byte_budget_counts_spaces_and_utf8() {
    let words = [
        WordInfo::new("я", 0.0, 0.1, 0.9, None),
        WordInfo::new("ты", 0.2, 0.3, 0.9, None),
        WordInfo::new("вы", 0.4, 0.5, 0.9, None),
    ];
    let segments = to_segments(&words, 7, 0);
    assert_eq!(segments.len(), 2);
    assert_eq!(segments[0].text, "я ты");
    assert_eq!(segments[0].words.len(), 2);
    assert_eq!(segments[1].words[0].word, "вы");
    assert_eq!(to_segments(&words, 6, 0).len(), 3);
}

#[test]
fn test_transcript_boundaries_are_strict_and_reset_after_a_break() {
    let words = [
        WordInfo::new("one", 0.0, 0.0, 0.9, None),
        WordInfo::new("two", 0.9, 30.0, 0.9, None),
        WordInfo::new("three! ", 30.0, 30.1, 0.9, None),
        WordInfo::new("four", 30.1, 30.2, 0.9, None),
        WordInfo::new("five", 30.2, 30.3, 0.9, None),
    ];
    let result = to_transcript_segments(&words);
    assert_eq!(result.len(), 3);
    assert_eq!(result[0].text, "one two");
    assert_eq!(result[1].text, "three! ");
    assert_eq!(result[2].text, "four five");
}
