use super::*;
use crate::inference::WordInfo;

fn meeting(size: usize) -> (Vec<LabeledTurn>, Vec<WordInfo>) {
    let turns = (0..size)
        .map(|i| LabeledTurn {
            start: i as f64,
            end: i as f64 + 1.0,
            speaker: (i % 4) as u32,
        })
        .collect();
    let words = (0..size)
        .map(|i| WordInfo::new("word", i as f64 + 0.1, i as f64 + 0.9, 0.8, None))
        .collect();
    (turns, words)
}

#[test]
fn test_ordered_speaker_assignment_avoids_quadratic_turn_search() {
    let (turns, mut words) = meeting(1000);
    TURN_CONTAINMENT_CHECKS.with(|count| count.set(0));
    assign_speakers_by_midpoint(&turns, &mut words);
    assert!(
        words
            .iter()
            .enumerate()
            .all(|(i, w)| w.speaker == Some((i % 4) as u32))
    );
    let comparisons = TURN_CONTAINMENT_CHECKS.with(|count| count.get());
    assert!(
        comparisons <= 2 * (turns.len() + words.len()),
        "{comparisons} turn containment checks"
    );
}
fn legacy(turns: &[LabeledTurn], words: &mut [WordInfo]) {
    for word in words {
        let mid = (word.start + word.end) / 2.0;
        if let Some(turn) = turns.iter().find(|t| t.start <= mid && t.end >= mid) {
            word.speaker = Some(turn.speaker);
        }
    }
}

fn assert_legacy_assignment(turns: &[LabeledTurn], mids: Vec<f64>) {
    let mut actual: Vec<_> = mids
        .into_iter()
        .map(|m| WordInfo::new("word", m, m, 0.8, Some(99)))
        .collect();
    let mut expected = actual.clone();
    legacy(turns, &mut expected);
    assign_speakers_by_midpoint(turns, &mut actual);
    assert_eq!(
        actual.iter().map(|w| w.speaker).collect::<Vec<_>>(),
        expected.iter().map(|w| w.speaker).collect::<Vec<_>>()
    );
}

#[test]
fn test_speaker_assignment_preserves_boundaries_gaps_overlaps_and_unsorted_inputs() {
    let cases = [
        vec![],
        vec![(0.0, 1.0), (1.0, 2.0), (3.0, 4.0)],
        vec![(0.0, 3.0), (1.0, 2.0)],
        vec![(3.0, 4.0), (0.0, 2.0)],
        vec![(0.0, 0.0), (0.0, 1.0), (1.0, 1.0)],
        vec![(f64::NAN, 2.0), (0.0, f64::INFINITY)],
        vec![(2.0, 1.0), (0.0, 3.0)],
    ];
    for intervals in cases {
        let turns: Vec<_> = intervals
            .into_iter()
            .enumerate()
            .map(|(i, (start, end))| LabeledTurn {
                start,
                end,
                speaker: i as u32,
            })
            .collect();
        for reverse in [false, true] {
            for nonfinite in [false, true] {
                let mut mids = vec![-1.0, 0.0, 0.5, 1.0, 2.0, 2.5, 3.0, 4.0, 5.0];
                if nonfinite {
                    mids.extend([f64::NAN, f64::INFINITY, f64::NEG_INFINITY]);
                }
                if reverse {
                    mids.reverse();
                }
                assert_legacy_assignment(&turns, mids);
            }
        }
        assign_speakers_by_midpoint(&turns, &mut []);
    }
}

#[test]
#[ignore = "synthetic assignment-only timing; run explicitly with --nocapture"]
fn benchmark_speaker_assignment_scaling() {
    // The candidate includes the test-only containment counter; these
    // debug timings are conservative and exclude embedding/clustering.
    for size in [100, 1000, 5000] {
        let (turns, template) = meeting(size);
        let mut old = Vec::new();
        let mut new = Vec::new();
        for round in 0..6 {
            for optimized in if round % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            } {
                let mut words = template.clone();
                let start = std::time::Instant::now();
                if optimized {
                    assign_speakers_by_midpoint(&turns, &mut words);
                } else {
                    legacy(&turns, &mut words);
                }
                let nanos = start.elapsed().as_nanos();
                std::hint::black_box(words);
                if optimized {
                    new.push(nanos);
                } else {
                    old.push(nanos);
                }
            }
        }
        old.sort_unstable();
        new.sort_unstable();
        eprintln!(
            "words={size} turns={size} legacy_median_ns={} ordered_median_ns={}",
            old[old.len() / 2],
            new[new.len() / 2]
        );
    }
}
