use super::*;
use crate::inference::audio::opus::{
    OPUS_DECODE_RATE, OpusStream, OpusTrack, decode_opus_channels,
};
use crate::inference::audio::pcm_source::ChannelSelect;
use crate::inference::audio::resample::{RESAMPLE_STAGING_FRAMES, ResampleTo16k};
use bytes::Bytes;
use symphonia::core::formats::{FormatReader, TrackType};
use symphonia::core::io::MediaSourceStream;

fn demux(bytes: &[u8]) -> anyhow::Result<Box<dyn FormatReader>> {
    let source = BytesMediaSource::new(Bytes::copy_from_slice(bytes));
    let mss = MediaSourceStream::new(Box::new(source), Default::default());
    Ok(symphonia::default::get_probe().probe(
        &Default::default(),
        mss,
        Default::default(),
        Default::default(),
    )?)
}

/// Whole-buffer decoding before streaming. Mix the completed planes and feed
/// the 48 kHz signal to the resampler in exact staging chunks.
pub(super) fn eager_opus_reference(bytes: &[u8]) -> anyhow::Result<Vec<f32>> {
    let mut format = demux(bytes)?;
    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| anyhow::anyhow!("no audio track"))?;
    let params = track
        .codec_params
        .as_ref()
        .and_then(|p| p.audio())
        .ok_or_else(|| anyhow::anyhow!("no audio params"))?;
    let track = OpusTrack {
        id: track.id,
        channels: params.channels.as_ref().map_or(1, |c| c.count()),
    };
    let mono = mix_channels_to_mono(&decode_opus_channels(
        &mut *format,
        track,
        (usize::MAX, f64::INFINITY),
        None,
    )?);
    let mut resampler = ResampleTo16k::new(SampleRate(OPUS_DECODE_RATE), None);
    for piece in mono.chunks(RESAMPLE_STAGING_FRAMES) {
        resampler.stage().extend_from_slice(piece);
        resampler.flush_full()?;
    }
    let mut out = Vec::new();
    resampler.finish_into(&mut out)?;
    Ok(out)
}

pub(super) fn check_file(bytes: &[u8], suffix: &str, expected_error: Option<&str>) {
    let mut tmp = tempfile::NamedTempFile::with_suffix(suffix).expect("temp file");
    std::io::Write::write_all(&mut tmp, bytes).expect("write temp file");
    let file = decode_audio_file(tmp.path().to_str().expect("utf-8 path"));
    let buffer = decode_audio_bytes(bytes);
    if let Some(expected) = expected_error {
        for result in [file, buffer] {
            assert!(result.is_err_and(|e| format!("{e:#}").contains(expected)));
        }
        return;
    }
    let file = file.expect("file must decode");
    let buffer = buffer.expect("bytes must decode");
    assert_eq!(file.len(), buffer.len());
    for (a, b) in file.iter().zip(buffer) {
        assert!((a - b).abs() < f32::EPSILON);
    }
}

pub(super) fn check_ffmpeg(ours: &[f32], reference_pcm: &[u8]) {
    let reference: Vec<f32> = reference_pcm
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| f32::from(i16::from_le_bytes(*c)) / 32768.0)
        .collect();

    assert!(
        ours.len() > 46_000 && ours.len() < 50_000,
        "unexpected decoded length {}",
        ours.len()
    );
    let rmse = best_lag_rmse(ours, &reference, 1024);
    assert!(
        rmse < 0.02,
        "Opus decode diverged from ffmpeg reference: RMSE {rmse}"
    );
}

pub(super) fn headers_only(data: &[u8]) -> &[u8] {
    let mut end = 0;
    for _ in 0..2 {
        let page = &data[end..];
        assert!(page.starts_with(b"OggS"), "fixture must have header pages");
        let segments = usize::from(page[26]);
        let body: usize = page[27..27 + segments]
            .iter()
            .map(|&s| usize::from(s))
            .sum();
        end += 27 + segments + body;
    }
    &data[..end]
}

pub(super) fn check_rate(name: &str, bytes: &[u8]) -> Vec<f32> {
    let pcm = decode_audio_bytes(bytes).unwrap_or_else(|e| panic!("{name} flat decode: {e:#}"));
    assert!(
        (46_000..50_000).contains(&pcm.len()),
        "{name}: decoded {} samples, expected ~48_000 (3 s at 16 kHz)",
        pcm.len()
    );
    // Lazy windowed path (FileWindows), not only the flat drain REST uses.
    let spec = WindowSpec::new(8_000, 8_000, 1_600);
    let mut windows = FileWindows::from_bytes(bytes::Bytes::copy_from_slice(bytes), spec, None)
        .unwrap_or_else(|e| panic!("{name} windows: {e:#}"));
    let mut n_windows = 0usize;
    while windows
        .next_window()
        .unwrap_or_else(|e| panic!("{name} next window: {e}"))
        .is_some()
    {
        n_windows += 1;
    }
    assert!(n_windows > 1, "{name}: expected more than one window");
    assert_eq!(
        windows.total_16k_samples(),
        pcm.len(),
        "{name}: windowed decode length diverged from flat"
    );
    // channels=split holds the whole Opus buffer, then resamples.
    let split = decode_audio_bytes_shared_channels(bytes::Bytes::copy_from_slice(bytes))
        .unwrap_or_else(|e| panic!("{name} split: {e:#}"));
    assert_eq!(split.len(), 1, "{name}: expected mono");
    assert_eq!(
        split[0].len(),
        pcm.len(),
        "{name}: split-channel length diverged from flat"
    );

    pcm
}

pub(super) fn check_mismatch(bytes: &[u8]) {
    assert!(
        decode_audio_bytes(bytes).is_err_and(|e| format!("{e:#}").contains("InputRateMismatch"))
    );
    assert!(
        FileWindows::from_bytes(
            bytes::Bytes::copy_from_slice(bytes),
            WindowSpec::new(8000, 8000, 1600),
            None
        )
        .err()
        .is_some_and(|e| format!("{e:#}").contains("InputRateMismatch"))
    );
    assert!(
        decode_audio_bytes_shared_channels(bytes::Bytes::copy_from_slice(bytes))
            .is_err_and(|e| format!("{e:#}").contains("InputRateMismatch"))
    );
}

fn check_malformed(stream: &mut OpusStream, toc: u8) {
    let mut oversized = vec![0; 1 + 1276];
    oversized[0] = toc;
    let mut before = vec![1.0];
    assert!(stream.decode_packet(&[], &mut before).is_err());
    let error = stream.decode_packet(&oversized, &mut before).unwrap_err();
    assert!(error.to_string().contains("1275"), "{error}");
    assert_eq!(before, [1.0]);
}

pub(super) fn check_stereo(file: &[u8]) -> anyhow::Result<()> {
    use opura::decoder::OpusDecoder;
    use opura::silk::{decoder::PcmChannels, resampler::OutputRate};
    let mut demux = demux(file)?;
    let mut reference = OpusDecoder::new(OutputRate::Khz48, PcmChannels::Stereo)?;
    let mut streams = [
        OpusStream::new(2, ChannelSelect::One(0))?,
        OpusStream::new(2, ChannelSelect::One(1))?,
    ];
    let first = demux.next_packet()?.expect("first fixture packet");
    let next = demux.next_packet()?.expect("next fixture packet");
    // A zero-byte packet is malformed. A single valid TOC with no payload
    // signals DTX and must advance the decoder by one 20 ms frame.
    let dtx = [first.data[0] & 0xfc];

    for (packet, frames) in [
        (&first.data[..], 2880),
        (&dtx[..], 960),
        (&next.data[..], 2880),
    ] {
        let expected = reference.decode(packet)?;
        assert_eq!(expected.samples_per_channel(), frames);
        for (channel, stream) in streams.iter_mut().enumerate() {
            if packet == dtx {
                check_malformed(stream, dtx[0]);
            }
            let mut output = Vec::new();
            assert_eq!(stream.decode_packet(packet, &mut output)?, frames);
            assert_eq!(output.len(), frames);
            for (frame, &sample) in output.iter().enumerate() {
                assert_eq!(
                    sample,
                    f32::from(expected.samples()[frame * 2 + channel]) / 32768.0,
                    "frame {frame}, channel {channel}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn test_repacketized_ogg_frames_preserve_pcm_and_decoder_state() -> anyhow::Result<()> {
    use anyhow::Context as _;
    let mut source = demux(TONE)?;
    let mut next = || source.next_packet()?.context("missing packet");
    let (a, b, c) = (next()?.data, next()?.data, next()?.data);
    let toc = a[0];
    let len = u8::try_from(a.len() - 1)?;
    assert_eq!((toc & 3, b[0], c[0], b.len()), (0, toc, toc, a.len()));
    let mut single = OpusStream::new(1, ChannelSelect::Mono)?;
    let mut packed = OpusStream::new(1, ChannelSelect::Mono)?;
    let (mut expected, mut actual) = (Vec::new(), Vec::new());
    let vbr = [toc | 3, 0x82, len];
    for (header, tail) in [(&[toc | 1][..], &b), (&[toc | 2, len], &c), (&vbr, &c)] {
        let packet = [header, &a[1..], &tail[1..]].concat();
        single.decode_packet(&a, &mut expected)?;
        single.decode_packet(tail, &mut expected)?;
        assert_eq!(packed.decode_packet(&packet, &mut actual)?, 1920);
    }
    single.decode_packet(&c, &mut expected)?;
    packed.decode_packet(&c, &mut actual)?;
    assert_eq!(actual, expected);
    Ok(())
}
