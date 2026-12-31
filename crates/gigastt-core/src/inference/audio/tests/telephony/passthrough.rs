use super::*;
use crate::inference::audio::resample::RESAMPLE_STAGING_FRAMES;
use std::sync::atomic::{AtomicUsize, Ordering};

fn reference(data: &[u8], codec: TelephonyCodec) -> Vec<f32> {
    let decoded = match codec {
        TelephonyCodec::G722 => ryf::decode_g722_mono(data),
        TelephonyCodec::Pcma => ryf::decode_g711_alaw(data, 16_000),
        TelephonyCodec::Pcmu => ryf::decode_g711_mulaw(data, 16_000),
    };
    decoded.unwrap().channels.remove(0)
}

#[test]
fn test_native_rate_preserves_pcm_and_cancellation_boundaries() {
    for (codec, rate, bytes) in [
        (TelephonyCodec::G722, 8_000, RESAMPLE_STAGING_FRAMES / 2 + 1),
        (
            TelephonyCodec::G722,
            16_000,
            RESAMPLE_STAGING_FRAMES / 2 + 1,
        ),
        (TelephonyCodec::Pcma, 16_000, RESAMPLE_STAGING_FRAMES + 1),
        (TelephonyCodec::Pcmu, 16_000, RESAMPLE_STAGING_FRAMES + 1),
    ] {
        let data: Vec<u8> = (0..bytes).map(|i| i as u8).collect();
        let expected = reference(&data, codec);
        let actual = decode_telephony_raw(&data, codec, rate).unwrap();
        assert_eq!(actual, expected);
        // Before and after the codec, two pieces, before and after finish.
        for stop in 0..=6 {
            let calls = AtomicUsize::new(0);
            let cancel = || calls.fetch_add(1, Ordering::Relaxed) == stop;
            let result =
                decode_telephony_raw_bounded_with_abort(&data, codec, rate, None, Some(&cancel));
            if stop < 6 {
                assert!(matches!(
                    result.unwrap_err().downcast_ref::<GigasttError>(),
                    Some(GigasttError::Cancelled)
                ));
            } else {
                assert_eq!(result.unwrap(), expected);
                assert_eq!(calls.load(Ordering::Relaxed), 6);
            }
        }
    }
}
