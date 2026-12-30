use super::progress_fields;

#[test]
fn test_unknown_duration_progress_keeps_processed_work() {
    assert_eq!(progress_fields(160_000, 1, 0.0), (10.0, 0));
    assert_eq!(progress_fields(320_000, 2, 0.0), (10.0, 0));
}

#[test]
fn test_channel_completion_is_bounded_and_monotonic() {
    for (step, seconds) in [0, 5, 10, 15, 20, 20].into_iter().enumerate() {
        let fields = progress_fields(step as u64 * 160_000, 2, 20.0);
        assert_eq!(fields, (f64::from(seconds), seconds * 5));
    }
}
