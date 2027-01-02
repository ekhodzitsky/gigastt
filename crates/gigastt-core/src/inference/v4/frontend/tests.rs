use super::*;

#[test]
fn test_v4_portable_fft_preserves_forward_geometry() {
    let mut pcm = [0.0; WINDOW];
    pcm[1] = 1.0;
    for (bin, [real, imaginary]) in fft320::fft(&pcm).into_iter().enumerate() {
        let angle = -std::f64::consts::TAU * bin as f64 / WINDOW as f64;
        assert!((f64::from(real) - angle.cos()).abs() < 1e-6);
        assert!((f64::from(imaginary) - angle.sin()).abs() < 1e-6);
    }
}

#[test]
#[cfg(feature = "v4-portable")]
fn test_v4_portable_frontend_padded_silence_and_finite_pcm() {
    let frontend = V4Frontend::with_mkl_dir(None).unwrap();
    let result = frontend.compute_padded(&[0.0; 960], 641).unwrap();
    let grid = result.grid;
    assert_eq!((grid.mel_frames(), grid.valid_mel_frames()), (5, 3));
    assert_eq!(result.values, vec![1e-9_f32.ln(); 5 * MELS]);
    assert!(result.trace.spectrum.iter().all(|&x| x == 0.0));
    assert!(result.trace.windowed.iter().all(|&x| x == 0.0));
    assert!(result.trace.power.iter().all(|&x| x == 0.0));
    assert!(result.trace.mel.iter().all(|&x| x == 0.0));
    assert!(frontend.compute(&[f32::NAN; WINDOW]).is_err());
    assert!(frontend.compute(&[f32::MAX; WINDOW]).is_err());
    assert!(frontend.compute(&[0.0; WINDOW - 1]).is_err());
}

#[test]
fn test_v4_portable_fft_matches_mkl_impulses_bitwise() {
    use crate::sha256::{Sha256, hex_lower};

    let mut hash = Sha256::new();
    for position in 0..WINDOW {
        let mut pcm = [0.0; WINDOW];
        pcm[position] = 1.0;
        for value in fft320::fft(&pcm).as_flattened() {
            hash.update(&value.to_le_bytes());
        }
    }
    // PyTorch 2.9.1+cpu, oneMKL 2024.2 (20240605), AVX2, one thread.
    assert_eq!(
        hex_lower(&hash.finalize()),
        "007aee5b9ca9fe56724b9b1bdc6bc1aefc14480c90717b3d5fb1ba45e148dc09"
    );
}

#[test]
fn test_v4_frontend_requires_portable_feature_to_omit_mkl() {
    let available = V4Frontend::with_mkl_dir(None).is_ok();
    assert_eq!(available, cfg!(feature = "v4-portable"));
}

#[test]
fn test_v4_portable_frontend_padded_features() {
    let frontend = V4Frontend::portable().unwrap();
    let mut pcm = [0.0; 960];
    pcm[37] = 0.5;
    let result = frontend.compute_padded(&pcm, 641).unwrap();
    let grid = result.grid;
    assert_eq!((grid.mel_frames(), grid.valid_mel_frames()), (5, 3));
    let trace = &result.trace;
    assert_eq!(trace.windowed.len(), 5 * WINDOW);
    assert_eq!(trace.spectrum.len(), 5 * BINS * 2);
    assert_eq!(trace.power.len(), 5 * BINS);
    assert_eq!(trace.mel.len(), 5 * MELS);
    let floor = 1e-9_f32.ln();
    assert!(result.values.iter().any(|&value| value > floor));
    let mut bands = result.values.as_chunks::<5>().0.iter();
    assert!(bands.all(|row| row[1..] == [floor; 4]));
    assert!(frontend.compute(&[f32::NAN; WINDOW]).is_err());
}

#[test]
fn test_v4_mkl_frame_geometry_rejects_invalid_inputs_before_native_call() {
    for n in [0, 1, 319, 480001] {
        assert!(V4Pcm::full(&vec![0.; n]).grid().is_err());
    }
    assert!(V4Pcm::full(&[f32::NAN; 320]).grid().is_err());
    assert!(V4Pcm::padded(&[0.; 320], 321).grid().is_err());
    let grid = V4Pcm::padded(&[0.; 960], 641).grid().unwrap();
    assert_eq!((grid.mel_frames(), grid.valid_mel_frames()), (5, 3));
}

#[test]
fn test_v4_mkl_aligned_buffer_and_exact_lengths() {
    let mut buffer = AlignedFloats::new(322 * 3, f32::NAN).unwrap();
    assert_eq!(buffer.as_mut_slice().len(), 322 * 3);
    assert_eq!(buffer.as_mut_slice().as_ptr().align_offset(64), 0);
    assert!(buffer.as_mut_slice().iter().all(|x| x.is_nan()));
    assert!(buffer.guards_intact());
    assert!(AlignedFloats::new(usize::MAX, 0.0).is_err());
}

#[test]
#[cfg(v4_mkl_runtime)]
fn test_v4_mkl_runtime_invalid_paths_are_rejected_without_load() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    assert!(mkl::validate_runtime_dir(&path.join("absent")).is_err());
    assert!(mkl::validate_runtime_dir(path).is_err());
    std::fs::create_dir(path.join("glibc-hwcaps")).unwrap();
    assert!(mkl::validate_runtime_dir(path).is_err());
}

#[test]
fn test_v4_mkl_log_clamp_has_author_bounds() {
    for value in [0.0, 1e-12, 1e-9] {
        assert_eq!(log_energy(value), 1e-9_f32.ln());
    }
    assert_eq!(log_energy(1.0), 0.0);
    assert_eq!(log_energy(1e9), 1e9_f32.ln());
    assert_eq!(log_energy(1e10), 1e9_f32.ln());
}

#[cfg(v4_mkl_runtime)]
mod parity;

/// Exact original author PCM, features and three archived spectra. This
/// ignored test runs the actual public API without loading any ASR sessions.
#[test]
#[ignore = "requires exact local v4 model pack, author fixtures and MKL side-load directory; no ASR"]
#[cfg(v4_mkl_runtime)]
fn test_v4_mkl_pinned_author_frontend_parity() {
    parity::run();
}

#[test]
fn test_v4_fft_radices_keep_impulse_flat() {
    use super::fft320::{fft5 as radix5, fft32 as radix32};

    let impulse = |i| if i == 0 { [1., 0.] } else { [0., 0.] };
    let (mut large, mut small) = (std::array::from_fn(impulse), std::array::from_fn(impulse));
    radix32::fft32(&mut large);
    radix5::fft5(&mut small);
    assert_eq!((large, small), ([[1., 0.]; 32], [[1., 0.]; 5]));
}
