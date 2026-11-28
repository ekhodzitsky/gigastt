use super::*;

fn parsed(count: usize, probabilities: &[f32]) -> Vec<std::ops::Range<usize>> {
    segmentation::segments(probabilities, count)
        .unwrap()
        .into_iter()
        .map(GigaamVadSegment::samples)
        .collect()
}

#[test]
fn test_vad_windows_preserve_global_stft_grid_and_short_tail() {
    assert!(windows(319).is_empty());
    assert_eq!(
        windows(320),
        vec![Window {
            first: 0,
            last: 320,
            mel: 1
        }]
    );
    let w = windows(526_240);
    assert_eq!(
        w,
        vec![
            Window {
                first: 0,
                last: 160_160,
                mel: 1_000
            },
            Window {
                first: 160_000,
                last: 320_160,
                mel: 1_000
            },
            Window {
                first: 320_000,
                last: 480_160,
                mel: 1_000
            },
            Window {
                first: 480_000,
                last: 526_240,
                mel: 288
            },
        ]
    );
    assert_eq!(w.iter().map(|x| x.mel.div_ceil(4)).sum::<usize>(), 822);
    let odd = windows(18_941);
    assert_eq!(
        odd,
        vec![Window {
            first: 0,
            last: 18_880,
            mel: 117
        }]
    );
}

#[test]
fn test_vad_short_speech_strict_minimum_and_eof() {
    assert!(parsed(1_600, &[0.9, 0.8, 0.6]).is_empty());
    assert_eq!(
        parsed(1_601, &[0.9, 0.8, 0.6]),
        std::iter::once(0..1_601).collect::<Vec<_>>()
    );
    assert!(parsed(3_840, &[0.8, 0.8, 0.34, 0.34, 0.34, 0.1]).is_empty());
    assert!(parsed(319, &[]).is_empty());
    assert!(parsed(0, &[]).is_empty());
}

#[test]
fn test_vad_hysteresis_uses_author_threshold_widening_and_gaps() {
    let literal = [0.8, 0.8, 0.8, 0.35, 0.4, 0.34999, 0.49, 0.49];
    assert_eq!(
        segmentation::speech_intervals(&literal, 0.32),
        vec![(0.0, 0.12)]
    );
    let reset = [0.8, 0.8, 0.8, 0.34, 0.34, 0.50, 0.34, 0.34, 0.34, 0.2];
    assert_eq!(
        segmentation::speech_intervals(&reset, 0.4),
        vec![(0.0, 0.24)]
    );
}

#[test]
fn test_vad_merge_pad_and_split_are_disjoint_and_preserve_edges() {
    for (start, expected) in [
        (20, std::iter::once(0..17_920).collect::<Vec<_>>()),
        (21, vec![0..5_120, 10_240..18_560]),
    ] {
        let mut ps = vec![0.1; 30];
        for i in [0, 1, 2, start, start + 1, start + 2] {
            ps[i] = 0.9;
        }
        assert_eq!(parsed(19_200, &ps), expected);
    }
    let mut long = vec![0.9; 1_280];
    assert_eq!(parsed(819_200, &long), vec![0..350_720, 350_720..819_200]);
    long[600] = 0.5;
    assert_eq!(parsed(819_200, &long), vec![0..384_000, 384_000..819_200]);
}

#[test]
fn test_vad_rejects_bad_probabilities_and_pcm_and_observes_abort() {
    assert!(segmentation::segments(&[f32::NAN], 320).is_err());
    assert!(segmentation::segments(&[1.1], 320).is_err());
    assert!(validate_input(&[f32::INFINITY], None).is_err());
    assert!(matches!(
        validate_input(&[0.0], Some(&AtomicBool::new(true))),
        Err(GigasttError::Cancelled)
    ));
    assert!(matches!(
        validate_sample_count(GIGAAM_VAD_MAX_INPUT_SAMPLES + 1),
        Err(GigasttError::AudioTooLong { .. })
    ));
}
