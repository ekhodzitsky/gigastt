use super::*;

// Reconstruct the previous retain path, including its two per-chunk
// copies, so exact PCM parity is not a comparison of the new path to itself.
fn former_retained_planes(data: Bytes) -> Vec<Vec<f32>> {
    let mut resamplers = Vec::new();
    let mut ready = Vec::new();
    let mut output = Vec::new();
    decode_reader(
        &mut Reader::bytes(data),
        stream_options(None),
        |frame, _| {
            if resamplers.is_empty() {
                resamplers = (0..frame.planar.len())
                    .map(|_| ResampleTo16k::new(SampleRate(frame.sample_rate), None))
                    .collect::<Vec<_>>();
                ready = vec![Vec::new(); frame.planar.len()];
                output = vec![Vec::new(); frame.planar.len()];
            }
            for (((resampler, ready), output), plane) in resamplers
                .iter_mut()
                .zip(&mut ready)
                .zip(&mut output)
                .zip(frame.planar)
            {
                resampler.stage().extend_from_slice(plane);
                resampler.flush_full().unwrap();
                resampler.drain_ready_into(ready);
                output.append(ready);
            }
            Ok(())
        },
    )
    .unwrap();
    for ((resampler, ready), output) in resamplers.iter_mut().zip(&mut ready).zip(&mut output) {
        resampler.finish_into(ready).unwrap();
        output.append(ready);
    }
    output
}

fn stereo_tones(samples: usize) -> (Vec<f32>, Vec<f32>) {
    let tone = |step: f32| {
        (0..samples)
            .map(|i| 0.2 * (i as f32 * step).sin())
            .collect()
    };
    (tone(0.05), tone(0.13))
}

fn assert_same_pcm(actual: &[Vec<f32>], expected: &[Vec<f32>]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert_eq!(actual.len(), expected.len());
        assert!(
            actual
                .iter()
                .zip(expected)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
}

#[test]
fn test_aac_retained_presentation_hint_is_bounded() {
    for (frames, budget, expected) in [
        (3_840_000, 3_840_000, Some(3_840_000)),
        (3_840_001, 3_840_000, None),
        (6_291_456, usize::MAX, Some(6_291_456)),
        (6_291_459, usize::MAX, None),
        (u64::MAX, usize::MAX, None),
        (0, usize::MAX, None),
    ] {
        assert_eq!(
            retained_source_hint(Some(frames), 48_000, 2, budget),
            expected,
            "{frames} frames"
        );
    }
    assert_eq!(retained_source_hint(Some(1), 0, 2, usize::MAX), None);
    assert_eq!(retained_source_hint(None, 48_000, 2, usize::MAX), None);
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_aac_retained_split_matches_former_chunk_copy_path() {
    for rate in [16_000, 44_100, 48_000] {
        let samples = rate as usize * 2 + 13;
        let (left, right) = stereo_tones(samples);
        for opts in [syom::EncodeOptions::adts(), syom::EncodeOptions::m4a()] {
            let data = Bytes::from(
                syom::encode_with(&[&left, &right], rate, &opts.with_bitrate_bps(64_000)).unwrap(),
            );
            let expected = former_retained_planes(data.clone());
            let (_, actual) = ChannelDecoder::new(Some(3.0), None, true)
                .process(Reader::bytes(data))
                .unwrap()
                .unwrap();
            assert_same_pcm(&actual, &expected);
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn test_aac_retained_m4a_split_reserves_presentation_not_geometric_growth() {
    let samples = 48_000 * 5 + 13;
    let (left, right) = stereo_tones(samples);
    let data = syom::encode_with(
        &[&left, &right],
        48_000,
        &syom::EncodeOptions::m4a().with_bitrate_bps(128_000),
    )
    .unwrap();
    let data = Bytes::from(data);
    let expected = former_retained_planes(data.clone());
    let (_, planes) = ChannelDecoder::new(Some(6.0), None, true)
        .process(Reader::bytes(data))
        .unwrap()
        .unwrap();
    assert_same_pcm(&planes, &expected);
    assert_eq!(planes.len(), 2);
    for plane in planes {
        let presentation = samples * 16_000 / 48_000;
        assert!((presentation - 1..=presentation).contains(&plane.len()));
        assert!(
            plane.capacity() <= presentation,
            "capacity {} for {} samples exceeds the bounded presentation hint {presentation}",
            plane.capacity(),
            plane.len()
        );
    }
}
