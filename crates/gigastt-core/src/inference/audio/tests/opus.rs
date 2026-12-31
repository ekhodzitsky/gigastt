use super::*;
mod reference;
use reference::{check_ffmpeg, check_file, eager_opus_reference};

const TONE: &[u8] = include_bytes!("../../../../tests/fixtures/opus/opus_tone.ogg");
const NO_EOS: &[u8] = include_bytes!("../../../../tests/fixtures/opus/opus_tone_no_eos.ogg");
const MULTI: &[u8] = include_bytes!("../../../../tests/fixtures/opus/opus_tone_60ms.ogg");
const LIVE: &[u8] = include_bytes!("../../../../tests/fixtures/opus/opus_tone_webm_live.webm");
const STRICT_WEBM: bool = cfg!(not(feature = "legacy-webm-opus"));

#[test]
#[cfg_attr(miri, ignore = "Opus decode plus resample does not finish under Miri")]
fn test_opus_streaming_decode_matches_whole_buffer() {
    // Opus used to be the one container that could not stream: the fallback
    // decoder accumulated every channel of the whole file before anything was
    // mixed or resampled, which is what kept it on the duration ceiling. It
    // decodes packet-by-packet now — and must yield the same samples, not
    // merely close ones.
    for (name, bytes) in [
        ("opus_tone.ogg", TONE),
        ("opus_tone_no_eos.ogg", NO_EOS),
        // Multi-frame packets: the per-packet decode now splits three frames
        // where the other fixtures carry one, so both paths must still agree.
        ("opus_tone_60ms.ogg", MULTI),
    ] {
        let streamed = decode_audio_bytes(bytes).expect("streaming decode");
        let eager = eager_opus_reference(bytes).expect("whole-buffer decode");
        assert!(!streamed.is_empty(), "{name} decoded to nothing");
        assert_eq!(streamed, eager, "{name}: streaming decode diverged");
    }
}

#[test]
#[cfg_attr(miri, ignore = "Opus decode plus resample does not finish under Miri")]
fn test_opus_streaming_windows_match_slice_over_flat_decode() {
    // The windowed source over an Opus stream must yield exactly what
    // `SliceWindows` yields over the same flat decode — the same guarantee the
    // symphonia-backed source carries.
    let bytes = bytes::Bytes::from_static(TONE);
    // A window shorter than the clip so the overlapping geometry is exercised.
    let spec = WindowSpec::new(16_000, 16_000, 3_200);
    let flat = crate::inference::audio::pcm_source::PcmSource::from_bytes(
        bytes.clone(),
        None,
        crate::inference::audio::pcm_source::ChannelSelect::Mono,
    )
    .expect("open flat")
    .drain_to_vec(None)
    .expect("drain");
    let mut src = FileWindows::from_bytes(bytes, spec, None).expect("open windows");
    let mut got = Vec::new();
    while let Some(w) = src.next_window().expect("window") {
        got.push((w.start_sample, w.samples.to_vec()));
    }
    let mut want = Vec::new();
    let mut sw = SliceWindows::new(&flat, spec);
    while let Some(w) = sw.next_window().expect("slice window") {
        want.push((w.start_sample, w.samples.to_vec()));
    }
    assert!(
        got.len() > 1,
        "expected the windowed regime, got {}",
        got.len()
    );
    assert_eq!(got, want);
    assert_eq!(src.total_16k_samples(), flat.len());
}

#[test]
fn test_push_mono_mix_matches_mix_channels_to_mono() {
    // The streaming decode mixes per packet; the whole-buffer one mixed the
    // finished per-channel buffers. Same arithmetic, pinned.
    for channels in [1usize, 2] {
        let frames = 97;
        let pcm: Vec<f32> = (0..frames * channels)
            .map(|i| ((i as f32) * 0.37).sin() * 0.8 - 0.13)
            .collect();
        let mut got = Vec::new();
        crate::inference::audio::opus::push_mono_mix(&pcm, channels, frames, &mut got);

        let per_channel: Vec<Vec<f32>> = (0..channels)
            .map(|c| (0..frames).map(|f| pcm[f * channels + c]).collect())
            .collect();
        assert_eq!(
            got,
            mix_channels_to_mono(&per_channel),
            "channels={channels}"
        );
    }
}

#[test]
fn test_is_recoverable_packet_eof_matches_unexpected_eof_only() {
    use std::io::{Error as IoError, ErrorKind};
    use symphonia::core::errors::Error as SymError;

    let eof = SymError::IoError(IoError::new(
        ErrorKind::UnexpectedEof,
        "unexpected end of file",
    ));
    assert!(is_recoverable_packet_eof(&eof));

    let other_io = SymError::IoError(IoError::other("disk full"));
    assert!(!is_recoverable_packet_eof(&other_io));

    let decode = SymError::DecodeError("bad page");
    assert!(!is_recoverable_packet_eof(&decode));

    let unsupported = SymError::Unsupported("codec");
    assert!(!is_recoverable_packet_eof(&unsupported));
}

#[test]
#[cfg_attr(miri, ignore = "Opus decode plus resample does not finish under Miri")]
fn test_decode_audio_bytes_opus_ogg_missing_eos_succeeds() {
    // Telegram Android (and some MediaRecorder paths) write Ogg/Opus without
    // the EOS flag on the final page. Symphonia then ends the demux with
    // UnexpectedEof instead of Ok(None). Soft-EOF must still return audio
    // (issue #217). Fixture is opus_tone.ogg with the EOS bit cleared and
    // the page CRC recomputed.
    let no_eos = NO_EOS;
    let with_eos = TONE;
    let decoded_no_eos = decode_audio_bytes(no_eos).expect("OGG/Opus without EOS must decode");
    let decoded_with_eos =
        decode_audio_bytes(with_eos).expect("OGG/Opus with EOS must still decode");
    assert!(
        !decoded_no_eos.is_empty(),
        "missing-EOS stream must yield non-empty PCM"
    );
    // Same content; length must match the EOS sibling within a sample or two.
    let delta = (decoded_no_eos.len() as i64 - decoded_with_eos.len() as i64).unsigned_abs();
    assert!(
        delta <= 2,
        "no-EOS length {} diverged from with-EOS length {}",
        decoded_no_eos.len(),
        decoded_with_eos.len()
    );
    // Spot-check a stretch of samples (pre-skip / tone body) for identity.
    let start = decoded_no_eos.len().min(decoded_with_eos.len()) / 4;
    let end = start + 1000;
    for (a, b) in decoded_no_eos[start..end]
        .iter()
        .zip(decoded_with_eos[start..end].iter())
    {
        assert!((a - b).abs() < f32::EPSILON);
    }
}

#[test]
#[cfg_attr(miri, ignore = "Opus decode plus resample does not finish under Miri")]
fn test_decode_audio_file_opus_missing_eos_matches_bytes() {
    check_file(NO_EOS, ".ogg", None);
}

#[test]
fn test_decode_audio_bytes_truncated_opus_headers_only_still_errors() {
    // Truncate after OpusHead+OpusTags pages so demux may open the track but
    // no audio packets arrive. Soft-EOF must NOT turn this into silence.
    let err =
        decode_audio_bytes(reference::headers_only(TONE)).expect_err("headers-only Opus must fail");
    let msg = format!("{err:#}");
    // Must not succeed with empty/near-empty PCM via soft-EOF.
    assert!(
        msg.contains("packet")
            || msg.contains("end of file")
            || msg.contains("audio")
            || msg.contains("Decode")
            || msg.contains("Unsupported")
            || msg.contains("malformed")
            || msg.contains("Opus")
            || msg.contains("track")
            || msg.contains("empty")
            || msg.contains("No "),
        "unexpected error for headers-only: {msg}"
    );
}

#[test]
fn test_decode_audio_bytes_random_bytes_still_errors() {
    let junk = [0u8; 64];
    assert!(decode_audio_bytes(&junk).is_err());
}

#[test]
#[cfg_attr(miri, ignore = "Opus decode plus resample does not finish under Miri")]
fn test_decode_audio_bytes_opus_ogg_matches_ffmpeg_reference() {
    // Independent-reference verification: `opus_tone.ogg` was ENCODED by
    // ffmpeg (libopus) and `opus_tone_ffmpeg.pcm` is ffmpeg's own DECODE
    // of it resampled to 16 kHz mono (see
    // scripts/fixtures/generate_opus_fixtures.sh). Our Opura decode is compared
    // against libopus, so the pure-Rust port is validated against a
    // second implementation rather than against itself. We do not trim
    // the OpusHead pre-skip (ffmpeg does), so the comparison runs at the
    // best lag. Tolerance: RMSE below 2% of full scale.
    let ogg = TONE;
    let reference_pcm = include_bytes!("../../../../tests/fixtures/opus/opus_tone_ffmpeg.pcm");
    let ours = decode_audio_bytes(ogg).expect("OGG/Opus must decode");
    check_ffmpeg(&ours, reference_pcm);
}

#[test]
#[cfg_attr(miri, ignore = "Opus decode plus resample does not finish under Miri")]
fn test_decode_audio_bytes_opus_code3_multiframe_matches_ffmpeg_reference() {
    // `opus_tone_60ms.ogg` carries 60 ms packets — three 20 ms CELT frames per
    // packet, code 3 CBR — which is what Chromium's MediaRecorder emits and no
    // other fixture exercises (`opus_tone.ogg` is code 0 throughout). Verified
    // against ffmpeg's own decode of the same file, so a packet split that
    // silently mis-slices the frames fails here rather than merely not erroring.
    let ogg = MULTI;
    let reference_pcm = include_bytes!("../../../../tests/fixtures/opus/opus_tone_60ms_ffmpeg.pcm");
    let ours = decode_audio_bytes(ogg).expect("multi-frame OGG/Opus must decode");
    check_ffmpeg(&ours, reference_pcm);
}

#[test]
#[cfg_attr(miri, ignore = "Opus decode plus resample does not finish under Miri")]
fn test_decode_audio_bytes_webm_opus_live_matches_ffmpeg_reference() {
    // A browser's MediaRecorder writes a *live* WebM: the Segment and every
    // Cluster carry an unknown size, because the length is not known while
    // recording. Nothing ffmpeg writes has that shape, so the fixture is built
    // by rewriting each Cluster's size to the unknown-size vint (see
    // scripts/fixtures/generate_opus_fixtures.sh) — the byte layout a browser produces.
    // Verified against ffmpeg's own decode of the same file.
    let webm = LIVE;
    let reference_pcm =
        include_bytes!("../../../../tests/fixtures/opus/opus_tone_webm_live_ffmpeg.pcm");
    let result = decode_audio_bytes(webm);
    if STRICT_WEBM {
        assert!(result.is_err_and(|e| format!("{e:#}").contains("PaddingExceedsDuration")));
        return;
    }
    let ours = result.expect("live WebM/Opus must decode");
    check_ffmpeg(&ours, reference_pcm);
}

#[test]
#[cfg_attr(miri, ignore = "Opus decode plus resample does not finish under Miri")]
fn test_decode_audio_file_webm_extension_matches_bytes() {
    // Uploads arrive as bytes and are sniffed by content; the CLI goes through
    // the path-based probe with a `.webm` hint. Both must reach the same
    // Matroska demuxer and produce the same samples.
    check_file(
        LIVE,
        ".webm",
        STRICT_WEBM.then_some("PaddingExceedsDuration"),
    );
}

#[test]
#[cfg_attr(miri, ignore = "Opus decode plus resample does not finish under Miri")]
fn test_opus_container_rate_tag_does_not_change_decoded_pcm() {
    // libopus always emits 48 kHz PCM (RFC 7845). These four files are one
    // encode of tone_src.wav; the 16 kHz copies only rewrite OpusHead's input
    // sample rate or the WebM SamplingFrequency (see
    // scripts/fixtures/generate_opus_fixtures.sh). A resampler built from the container
    // tag treats that 48 kHz PCM as 16 kHz and returns ~3× as many samples,
    // which is what a browser MediaRecorder WebM does. 3 s at 16 kHz.
    let ogg48 = include_bytes!("../../../../tests/fixtures/opus/opus_rate48.ogg");
    let ogg16 = include_bytes!("../../../../tests/fixtures/opus/opus_head16.ogg");
    let webm48 = include_bytes!("../../../../tests/fixtures/opus/opus_rate48.webm");
    let webm16 = include_bytes!("../../../../tests/fixtures/opus/opus_sf16.webm");
    let flat48 = reference::check_rate("ogg input 48 kHz", ogg48);
    let flat16 = reference::check_rate("ogg input 16 kHz", ogg16);
    let webm = reference::check_rate("webm sampling 48 kHz", webm48);
    if STRICT_WEBM {
        reference::check_mismatch(webm16);
    } else {
        assert_eq!(
            webm,
            reference::check_rate("webm sampling 16 kHz", webm16),
            "WebM SamplingFrequency changed the PCM"
        );
    }
    assert_eq!(flat48, flat16, "OpusHead input rate changed the PCM");
}

#[test]
#[cfg_attr(miri, ignore = "Opus decode plus resample does not finish under Miri")]
fn test_decode_audio_file_opus_extension_matches_bytes() {
    // The file path probes with an `.opus` extension hint; the bytes path
    // sniffs content only. Both must decode the same OGG/Opus stream
    // identically (the CLI transcribes via `decode_audio_file`).
    check_file(TONE, ".opus", None);
}

/// Compare the shared packet path against Opura decoding the original, unsplit
/// three-frame stereo packets. Each output channel must advance by 2880 samples.
#[test]
fn test_opura_stereo_multiframe_matches_unsplit_packets() -> anyhow::Result<()> {
    reference::check_stereo(MULTI)
}
