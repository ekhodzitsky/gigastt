use super::*;
use crate::inference::TranscriptAssembler;

fn update(retained: usize, words: Vec<WordInfo>, channel: Option<usize>) -> WordUpdate {
    WordUpdate {
        retained,
        words,
        channel,
    }
}

fn words(start: usize, count: usize) -> Vec<WordInfo> {
    (start..start + count)
        .map(|n| WordInfo::new(format!("word{n}"), n as f64, n as f64 + 0.5, 0.9, None))
        .collect()
}

fn assert_legacy(segment: &TranscriptSegment, words: Vec<WordInfo>) {
    let mut assembler = TranscriptAssembler::new();
    assembler.append(words);
    assert_eq!(
        serde_json::to_value(segment).unwrap(),
        serde_json::to_value(assembler.partial(123.0)).unwrap()
    );
}

#[test]
fn test_snapshot_replacements_match_full_rebuild_after_every_update() {
    let snapshot = TranscriptSnapshot::default();
    let mut publisher = SnapshotPublisher::default();
    let mut expected = Vec::new();
    for (retained, start, count) in [
        (0, 0, 20),
        (15, 30, 12),
        (2, 50, 3),
        (5, 60, 20),
        (1, 80, 0),
        (0, 0, 0),
        (0, 90, 4),
    ] {
        expected.truncate(retained);
        expected.extend(words(start, count));
        publisher.publish(
            &snapshot,
            update(retained, words(start, count), None),
            123.0,
        );
        assert_legacy(&snapshot.get().unwrap(), expected.clone());
    }
}

#[test]
fn test_snapshot_deep_chain_drop_and_truncation_are_bounded() {
    let snapshot = TranscriptSnapshot::default();
    let mut publisher = SnapshotPublisher::default();
    let depth = if cfg!(miri) { 40 } else { 20_000 };
    for n in 0..depth {
        publisher.publish(&snapshot, update(n, words(n, 1), None), 123.0);
    }
    assert_eq!(snapshot.get().unwrap().words.len(), depth);
    assert!(format!("{snapshot:?}").len() < 512);
    publisher.publish(&snapshot, update(1, words(depth, 2), None), 123.0);
    assert_eq!(snapshot.get().unwrap().words.len(), 3);
    snapshot.clear();
    assert!(snapshot.get().is_none());
    for n in 0..depth {
        publisher.publish(&snapshot, update(n, words(n, 1), None), 123.0);
    }
    drop(snapshot);
}

#[test]
fn test_snapshot_truncated_chunk_does_not_retain_abandoned_storage() {
    let snapshot = TranscriptSnapshot::default();
    let mut publisher = SnapshotPublisher::default();
    publisher.publish(&snapshot, update(0, words(0, 1025), None), 123.0);
    for retained in [512, 128, 32, 8, 1] {
        publisher.publish(&snapshot, update(retained, Vec::new(), None), 123.0);
        let guard = snapshot.0.lock();
        let Some(SnapshotData::File { channels, .. }) = &*guard else {
            panic!("file snapshot")
        };
        let head = channels[0].as_ref().unwrap();
        assert!(head.words.len() <= 2 * retained);
    }
}

#[test]
fn test_snapshot_concurrent_readers_see_complete_consistent_updates() {
    let snapshot = TranscriptSnapshot::default();
    let mut publisher = SnapshotPublisher::default();
    let iterations = if cfg!(miri) { 16 } else { 256 };
    std::thread::scope(|scope| {
        scope.spawn(|| {
            for n in 0..iterations {
                publisher.publish(&snapshot, update(n, words(n, 1), None), 123.0);
            }
        });
        for _ in 0..4 {
            scope.spawn(|| {
                for _ in 0..iterations {
                    if let Some(segment) = snapshot.get() {
                        assert_legacy(&segment, words(0, segment.words.len()));
                    }
                }
            });
        }
    });
    assert_eq!(snapshot.get().unwrap().words.len(), iterations);
}

#[test]
fn test_snapshot_channel_updates_preserve_ties_and_completed_channels() {
    use crate::inference::{TranscribeResult, merge_channel_results};
    let snapshot = TranscriptSnapshot::default();
    let mut publisher = SnapshotPublisher::default();
    let mut expected = [Vec::new(), Vec::new()];
    for (channel, retained, start, count) in
        [(0, 0, 0, 5), (0, 3, 3, 5), (1, 0, 0, 4), (1, 2, 2, 5)]
    {
        expected[channel].truncate(retained);
        expected[channel].extend(words(start, count));
        publisher.publish(
            &snapshot,
            update(retained, words(start, count), Some(channel)),
            123.0,
        );
        let merged = merge_channel_results(
            expected
                .iter()
                .map(|words| TranscribeResult {
                    words: words.clone(),
                    text: String::new(),
                    duration_s: 0.0,
                    confidence: None,
                })
                .collect(),
        );
        assert_legacy(&snapshot.get().unwrap(), merged.words);
    }
    publisher.publish(&snapshot, update(0, words(30, 1), Some(0)), 123.0);
    assert_eq!(snapshot.get().unwrap().words.len(), 1);
}

#[test]
fn test_snapshot_empty_word_spacing_matches_legacy_assembler() {
    let snapshot = TranscriptSnapshot::default();
    let mut publisher = SnapshotPublisher::default();
    for (labels, expected) in [
        (vec!["", "a"], "a"),
        (vec!["", "", "a", "", "b", ""], "a  b "),
        (vec!["", ""], ""),
    ] {
        let words: Vec<_> = labels
            .into_iter()
            .map(|label| WordInfo::new(label, 0.0, 1.0, 0.8, None))
            .collect();
        publisher.publish(&snapshot, update(0, words.clone(), None), 123.0);
        let segment = snapshot.get().unwrap();
        assert_eq!(segment.text, expected);
        assert_legacy(&segment, words);
    }
}

#[test]
fn test_first_publication_on_later_channel_replaces_previous_request() {
    let snapshot = TranscriptSnapshot::default();
    let mut publisher = SnapshotPublisher::default();
    publisher.publish(&snapshot, update(0, words(100, 4), Some(0)), 123.0);
    publisher.publish(&snapshot, update(0, words(200, 4), Some(1)), 123.0);
    // The next request's first channel is empty and publishes no window.
    publisher = SnapshotPublisher::default();
    publisher.publish(&snapshot, update(0, words(0, 2), Some(1)), 123.0);
    let result = snapshot.get().unwrap();
    assert_eq!(result.words.len(), 2);
    assert!(result.words.iter().all(|word| word.speaker == Some(1)));
    assert_eq!(result.text, "word0 word1");
}

#[test]
fn test_independent_publishers_share_snapshot_without_mixing_histories() {
    let snapshot = TranscriptSnapshot::default();
    let mut first = SnapshotPublisher::default();
    let mut second = SnapshotPublisher::default();
    first.publish(&snapshot, update(0, words(0, 100), None), 123.0);
    second.publish(&snapshot, update(0, words(200, 20), None), 123.0);
    first.publish(&snapshot, update(90, words(90, 20), None), 123.0);
    assert_legacy(&snapshot.get().unwrap(), words(0, 110));
    second.publish(&snapshot, update(15, words(215, 20), None), 123.0);
    assert_legacy(&snapshot.get().unwrap(), words(200, 35));
}
