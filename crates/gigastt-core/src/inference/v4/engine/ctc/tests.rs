use super::*;

fn flat_rows(labels: &[usize], classes: usize) -> Vec<f32> {
    labels
        .iter()
        .flat_map(|&l| (0..classes).map(move |i| if i == l { -0.25 } else { -5.0 }))
        .collect()
}

#[test]
fn test_ctc_collapse_keeps_repetitions_separated_by_blank_and_literal_spaces() {
    let grid = V4FrameGrid::new(6400, 6400).unwrap();
    let vocab = [' ', 'a', '!'];
    let labels = [1, 1, 3, 1, 0, 0, 2, 3, 2, 3];
    let data = flat_rows(&labels, 4);
    let output = interpret(&data, &vocab, TranscriptStyle::Raw, grid).unwrap();
    assert_eq!(output.text, "aa !!");
    assert_eq!(
        output
            .tokens
            .iter()
            .map(|t| (t.id, t.frame))
            .collect::<Vec<_>>(),
        [(1, 0), (1, 3), (0, 4), (2, 6), (2, 8)]
    );
    assert_eq!(
        output
            .words
            .iter()
            .map(|w| (w.word.as_str(), w.start, w.end))
            .collect::<Vec<_>>(),
        [("aa", 0.0, 0.16), ("!!", 0.24, 0.36)]
    );
    assert!(
        output
            .tokens
            .iter()
            .all(|t| (t.confidence - (-0.25_f64).exp()).abs() < 1e-12)
    );
    assert!((output.confidence.unwrap() - (-0.25_f32).exp()).abs() < 1e-6);
}

#[test]
fn test_ctc_valid_prefix_and_first_argmax_tie() {
    let grid = V4FrameGrid::new(960, 641).unwrap();
    let mut data = flat_rows(&[1, 2], 4);
    data[0] = data[1];
    let output = interpret(&data, &[' ', 'a', '!'], TranscriptStyle::E2e, grid).unwrap();
    assert_eq!(output.text, " ");
    assert!(output.words.is_empty());
    assert_eq!(output.confidence, None);
    assert_eq!(
        output
            .tokens
            .iter()
            .map(|t| (t.id, t.frame))
            .collect::<Vec<_>>(),
        [(0, 0)]
    );
    assert_eq!(output.duration_s, 641.0 / 16000.0);
    assert!(interpret(&data[..4], &[' ', 'a', '!'], TranscriptStyle::E2e, grid).is_err());
    data[1] = f32::NAN;
    assert!(interpret(&data, &[' ', 'a', '!'], TranscriptStyle::E2e, grid).is_err());
}

struct ProbeHead {
    calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    cancel: std::sync::Arc<AtomicBool>,
    cancel_during_call: bool,
    classes: usize,
}

impl RuntimeSession for ProbeHead {
    fn run(&self, input: &[Tensor]) -> Result<Vec<Tensor>, crate::runtime::RuntimeError> {
        use std::sync::atomic::Ordering;
        self.calls.fetch_add(1, Ordering::Relaxed);
        assert_eq!(input.len(), 1);
        assert_eq!(input[0].shape().dims(), &[1, 768, 2]);
        if self.cancel_during_call {
            self.cancel.store(true, Ordering::Relaxed);
        }
        Ok(vec![
            decode::f32_tensor(&[1, 2, self.classes], vec![-4.0; 2 * self.classes]).unwrap(),
        ])
    }
}

#[test]
fn test_ctc_rejects_wrong_head_output_and_honors_cancellation() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    let input = decode::f32_tensor(&[1, 768, 2], vec![0.0; 1536]).unwrap();
    let grid = V4FrameGrid::new(960, 641).unwrap();
    let flag = Arc::new(AtomicBool::new(true));
    let calls = Arc::new(AtomicUsize::new(0));
    let head = |classes, cancel_during_call| CtcHead {
        session: Box::new(ProbeHead {
            calls: calls.clone(),
            cancel: flag.clone(),
            cancel_during_call,
            classes,
        }),
        vocabulary: vec![' ', 'a', '!'],
        style: TranscriptStyle::Raw,
    };

    assert!(matches!(
        head(4, false).decode(&input, grid, Some(&flag)),
        Err(GigasttError::Cancelled)
    ));
    assert_eq!(calls.load(Ordering::Relaxed), 0);

    flag.store(false, Ordering::Relaxed);
    assert!(matches!(
        head(4, true).decode(&input, grid, Some(&flag)),
        Err(GigasttError::Cancelled)
    ));
    assert_eq!(calls.load(Ordering::Relaxed), 1);

    flag.store(false, Ordering::Relaxed);
    assert!(matches!(
        head(3, false).decode(&input, grid, Some(&flag)),
        Err(GigasttError::Inference { .. })
    ));
    assert_eq!(calls.load(Ordering::Relaxed), 2);
}

#[test]
fn test_ctc_preserves_literal_repeated_spaces_without_fabricating_words() {
    let grid = V4FrameGrid::new(2240, 2240).unwrap();
    let out = interpret(
        &flat_rows(&[0, 2, 0, 2], 3),
        &[' ', 'a'],
        TranscriptStyle::Raw,
        grid,
    )
    .unwrap();
    assert_eq!(out.text, "  ");
    assert_eq!(
        out.tokens.iter().map(|t| t.frame).collect::<Vec<_>>(),
        [0, 2]
    );
    assert!(out.words.is_empty());
    assert_eq!(out.confidence, None);
}

#[test]
fn test_ctc_word_timing_uses_lexical_characters() {
    let grid = V4FrameGrid::new(6400, 6400).unwrap();
    let vocab = [' ', '«', 'Я', '！', '…'];
    let labels = [1, 5, 2, 5, 3, 0, 4, 5, 3, 5];
    let output = interpret(&flat_rows(&labels, 6), &vocab, TranscriptStyle::E2e, grid).unwrap();
    assert_eq!(output.text, "«Я！ …！");
    assert_eq!(output.word_spans, [0..3, 4..6]);
    assert_eq!(
        output.tokens.iter().map(|t| t.frame).collect::<Vec<_>>(),
        [0, 2, 4, 5, 6, 8],
    );
    let words = output
        .words
        .iter()
        .map(|w| (w.word.as_str(), w.start, w.end))
        .collect::<Vec<_>>();
    let (start, end) = grid.frame_bounds(2).unwrap();
    let punctuation_start = grid.frame_bounds(6).unwrap().0;
    let punctuation_end = grid.frame_bounds(8).unwrap().1;
    assert_eq!(
        words,
        [
            ("«Я！", start, end),
            ("…！", punctuation_start, punctuation_end)
        ]
    );
}

pub(super) fn bounded_close(actual: f64, expected: &serde_json::Value, tolerance: f64) -> bool {
    expected
        .as_f64()
        .is_some_and(|e| (actual - e).abs() <= tolerance)
}
