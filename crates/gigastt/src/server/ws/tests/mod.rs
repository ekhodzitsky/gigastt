mod idle;
use super::FAR_FUTURE;

#[test]
fn test_diagnostic_prefix_respects_byte_limit() {
    use super::diagnostic_prefix;

    assert_eq!(diagnostic_prefix("", 100), "");
    assert_eq!(diagnostic_prefix("short text", 100), "short text");
    let text = "a".repeat(101);
    assert_eq!(diagnostic_prefix(&text, 100), "a".repeat(100));
    assert_eq!(diagnostic_prefix(&text[..100], 100), &text[..100]);
}

#[test]
fn test_diagnostic_prefix_preserves_utf8_boundaries() {
    use super::diagnostic_prefix;

    // Pure string rendering only: include characters of varying byte widths.
    let text = "café 猫 🌍";
    for limit in 0..=text.len() + 1 {
        let prefix = diagnostic_prefix(text, limit);
        assert!(prefix.len() <= limit);
        assert!(text.starts_with(prefix));
        if let Some(next) = text[prefix.len()..].chars().next() {
            assert!(prefix.len() + next.len_utf8() > limit);
        }
    }
}

#[test]
fn test_keepalive_close_threshold_and_reset() {
    use super::{WS_MAX_MISSED_PONGS, keepalive_should_close};

    let mut unanswered = 0u32;
    while !keepalive_should_close(unanswered) {
        unanswered += 1;
        assert!(unanswered <= 16);
    }
    assert_eq!(unanswered, WS_MAX_MISSED_PONGS);
    assert!(!keepalive_should_close(0));
    assert!(!keepalive_should_close(WS_MAX_MISSED_PONGS - 1));
}

#[test]
fn test_session_deadline_does_not_overflow_instant() {
    // `0` and a duration that cannot fit in `Instant` used to panic at
    // connect (`u64::MAX / 2` seconds). Both must park ~30 years out.
    let disabled = horizon(0);
    assert!(disabled > std::time::Duration::from_secs(86_400 * 365));
    assert!(disabled <= FAR_FUTURE + std::time::Duration::from_secs(2));

    let overflow = horizon(u64::MAX);
    assert!(overflow > std::time::Duration::from_secs(86_400 * 365));
    assert!(overflow <= FAR_FUTURE + std::time::Duration::from_secs(2));

    let capped = horizon(3600);
    assert!(capped >= std::time::Duration::from_secs(3600));
    assert!(capped < std::time::Duration::from_secs(3602));
}

fn horizon(max_session_secs: u64) -> std::time::Duration {
    let before = tokio::time::Instant::now();
    super::session_deadline(max_session_secs).saturating_duration_since(before)
}
