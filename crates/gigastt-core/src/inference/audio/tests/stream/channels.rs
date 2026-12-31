//! Stereo fixtures and independent streaming checks.
use super::*;

pub(super) fn check_dual_mono(label: &str, left: Vec<f32>, right: Vec<f32>) {
    let batch = crate::inference::audio::decode::normalized_correlation_for_test(&left, &right);
    // Feed in irregular blocks so the recurrence is exercised across pushes.
    let mut det = DualMonoDetector::new();
    let mut i = 0;
    let mut step = 1;
    while i < left.len() {
        let end = (i + step).min(left.len());
        det.push(&left[i..end], &right[i..end]);
        i = end;
        step = step % 1_237 + 1;
    }
    assert!(
        (det.correlation() - batch).abs() < 1e-6,
        "{label}: streaming {} vs batch {batch}",
        det.correlation()
    );
    let want = is_dual_mono(&[left, right]);
    assert_eq!(det.is_dual_mono(), want, "{label}: verdict diverged");
}

#[cfg(feature = "file-decode")]
pub(super) fn check_scan(label: &str, left: &[f32], right: &[f32], rate: u32) {
    let wav = stereo_wav(left, right, rate);
    let batch = decode_audio_bytes_shared_channels(wav.clone()).expect("batch");
    let want = is_dual_mono(&batch);
    let scan = scan_channels(wav, None).expect("scan");
    assert_eq!(scan.channels, 2, "{label} @{rate}");
    assert_eq!(
        scan.dual_mono, want,
        "{label} @{rate}: scan verdict diverged from batch"
    );
    assert_eq!(
        scan.mono_fallback_reason().is_some(),
        want,
        "{label} @{rate}"
    );
}

#[cfg(feature = "file-decode")]
fn benchmark_samples(
    body: Bytes,
    scan: &ChannelScan,
    retained: Option<Vec<Vec<f32>>>,
    vad: bool,
) -> usize {
    use crate::inference::audio::stream::{FileWindows, PcmWindows, WindowSpec};
    let mut samples = 0;
    if scan.mono_fallback_reason().is_some() {
        // Measure container decoding only; VAD inference and its speech-window buffer
        // are excluded. Its raw source uses this same two-second pull geometry.
        let mut source = AudioChunks::from_bytes(body, 32_000, None).expect("mono source");
        while let Some(chunk) = source.next_chunk().expect("mono chunk") {
            samples += chunk.len();
        }
    } else if vad {
        samples = retained
            .unwrap_or_else(|| decode_audio_bytes_shared_channels(body).expect("channel decode"))
            .iter()
            .map(Vec::len)
            .sum();
    } else {
        for channel in 0..scan.channels {
            let mut source = FileWindows::from_bytes_channel(
                body.clone(),
                WindowSpec::new(480_000, 384_000, 32_000),
                None,
                channel,
            )
            .expect("channel source");
            while let Some(window) = source.next_window().expect("channel window") {
                std::hint::black_box(window.samples);
            }
            samples += source.total_16k_samples();
        }
    }

    samples
}

/// Two-channel PCM16 WAV with the given channels.
#[cfg(feature = "file-decode")]
pub(in crate::inference::audio) fn stereo_wav(
    left: &[f32],
    right: &[f32],
    rate: u32,
) -> bytes::Bytes {
    let n = left.len().min(right.len());
    let quantize = |samples: &[f32]| {
        samples[..n]
            .iter()
            .map(|s| (s.clamp(-1., 1.) * i16::MAX as f32) as i16)
            .collect::<Vec<_>>()
    };
    Bytes::from(make_stereo_wav_bytes(
        &quantize(left),
        &quantize(right),
        rate,
    ))
}

#[cfg(feature = "file-decode")]
pub(super) fn benchmark_decode() {
    let Ok(path) = std::env::var("GIGASTT_STEREO_BENCH_FILE") else {
        eprintln!("Skipping manual container benchmark: set GIGASTT_STEREO_BENCH_FILE");
        return;
    };
    let vad = std::env::var("GIGASTT_STEREO_BENCH_VAD").expect("VAD mode required") == "1";
    let body = bytes::Bytes::from(std::fs::read(&path).expect("read fixture"));
    let started = std::time::Instant::now();
    let reuse = std::env::var("GIGASTT_STEREO_BENCH_REUSE").is_ok_and(|value| value == "1");
    let mut retained = None;
    crate::inference::audio::opus::CHANNEL_DECODE_PASSES.with(|count| count.set(0));
    let scan = if reuse {
        assert!(vad, "retained preparation is only for VAD");
        let prepared = prepare_channels_for_vad(body.clone(), None).expect("prepare");
        retained = prepared.decoded;
        prepared.scan
    } else {
        scan_channels(body.clone(), None).expect("scan")
    };
    let scanned = started.elapsed();

    let samples = benchmark_samples(body, &scan, retained, vad);
    println!(
        "vad={vad} channels={} dual_mono={} samples={samples} opus_whole_passes={} scan_ms={:.3} total_ms={:.3}",
        scan.channels,
        scan.dual_mono,
        crate::inference::audio::opus::CHANNEL_DECODE_PASSES.with(|count| count.get()),
        scanned.as_secs_f64() * 1000.,
        started.elapsed().as_secs_f64() * 1000.
    );
}
