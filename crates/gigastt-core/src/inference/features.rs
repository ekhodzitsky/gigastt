//! Log-mel spectrogram feature extraction for GigaAM v3.

use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use std::f32::consts::PI;
use std::sync::Arc;

/// One HTK triangular mel band as a contiguous sparse slice of FFT bins.
///
/// Triangle filters are zero outside `[start, start + weights.len())`, so the
/// dense `[n_mels × n_freqs]` multiply (mostly zeros) is replaced by a tight
/// weighted sum over the non-zero support only — same math, fewer MACs.
#[derive(Clone, Debug)]
struct SparseMelBand {
    /// First FFT bin with a non-zero weight for this band.
    start: usize,
    /// Contiguous non-zero weights starting at `start`.
    weights: Vec<f32>,
}

/// Reusable working storage, distinct from the channel-major mel output.
pub(super) struct MelBuffers<'a> {
    pub(super) fft_input: &'a mut Vec<Complex<f32>>,
    pub(super) power: &'a mut Vec<f32>,
}

impl MelBuffers<'_> {
    fn prepare(&mut self, mel: &MelSpectrogram) {
        let fft_len = mel.n_fft + mel.fft.get_inplace_scratch_len();
        if self.fft_input.len() < fft_len {
            self.fft_input.resize(fft_len, Complex::default());
        }
        let bins = mel.n_fft / 2 + 1;
        if self.power.len() < bins {
            self.power.resize(bins, 0.0);
        }
    }

    fn spectrum(&mut self, mel: &MelSpectrogram, frame: &[f32]) -> &[f32] {
        let (input, scratch) = self.fft_input.split_at_mut(mel.n_fft);
        for ((bin, sample), weight) in input.iter_mut().zip(frame).zip(&mel.window) {
            *bin = Complex::new(sample * weight, 0.0);
        }
        mel.fft.process_with_scratch(input, scratch);
        let power = &mut self.power[..mel.n_fft / 2 + 1];
        for (value, bin) in power.iter_mut().zip(input) {
            *value = bin.norm_sqr();
        }
        power
    }
}

pub struct MelSpectrogram {
    n_fft: usize,
    hop_length: usize,
    window: Vec<f32>,
    /// Sparse HTK mel filterbank (one band per mel bin).
    mel_bands: Vec<SparseMelBand>,
    fft: Arc<dyn Fft<f32>>,
    author_frontend: bool,
}

impl Default for MelSpectrogram {
    fn default() -> Self {
        Self::new()
    }
}

impl MelSpectrogram {
    pub fn new() -> Self {
        let n_fft = super::N_FFT;
        // Hann window
        let window: Vec<f32> = (0..n_fft)
            .map(|n| 0.5 * (1.0 - (2.0 * PI * n as f32 / (n_fft - 1) as f32).cos()))
            .collect();

        Self::from_coefficients(window, &Self::create_mel_filterbank(), false)
    }

    fn hz_to_mel(hz: f32) -> f32 {
        2595.0 * (1.0 + hz / 700.0).log10()
    }

    fn mel_to_hz(mel: f32) -> f32 {
        700.0 * (10.0_f32.powf(mel / 2595.0) - 1.0)
    }

    fn create_mel_filterbank() -> Vec<f32> {
        let n_fft = super::N_FFT;
        let n_mels = super::N_MELS;
        let sample_rate = 16000.0_f32;
        let n_freqs = n_fft / 2 + 1;
        let mel_min = Self::hz_to_mel(0.0);
        let mel_max = Self::hz_to_mel(sample_rate / 2.0);

        // Equally spaced HTK mel points mapped to fractional FFT bin indices.
        let bin_points: Vec<f32> = (0..=(n_mels + 1))
            .map(|i| mel_min + (mel_max - mel_min) * i as f32 / (n_mels + 1) as f32)
            .map(|mel| Self::mel_to_hz(mel) * n_fft as f32 / sample_rate)
            .collect();
        let mut filterbank = vec![0.0_f32; n_mels * n_freqs];

        for m in 0..n_mels {
            let f_left = bin_points[m];
            let f_center = bin_points[m + 1];
            let f_right = bin_points[m + 2];

            let row_start = m * n_freqs;
            for k in 0..n_freqs {
                let freq = k as f32;
                let val = if freq >= f_left && freq <= f_center && f_center > f_left {
                    (freq - f_left) / (f_center - f_left)
                } else if freq > f_center && freq <= f_right && f_right > f_center {
                    (f_right - freq) / (f_right - f_center)
                } else {
                    0.0
                };
                filterbank[row_start + k] = val;
            }
        }

        filterbank
    }

    /// Exact checkpoint frontend, selected only for the E2E recognition head.
    pub(crate) fn new_e2e_rnnt() -> Self {
        let n_fft = super::N_FFT;
        // Checkpoint buffers are BF16-rounded, including the periodic Hann window.
        let window = Self::decode_frontend_coefficients(&Self::FRONTEND[..n_fft * 2]);
        Self::from_coefficients(window, &Self::checkpoint_mel_filterbank(), true)
    }

    fn from_coefficients(window: Vec<f32>, filterbank: &[f32], author_frontend: bool) -> Self {
        let n_fft = super::N_FFT;
        let hop_length = super::HOP_LENGTH;
        let mel_bands = Self::sparsify_mel_filterbank(filterbank, super::N_MELS, n_fft / 2 + 1);

        // Pre-plan FFT
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(n_fft);

        Self {
            n_fft,
            hop_length,
            window,
            mel_bands,
            fft,
            author_frontend,
        }
    }

    // GigaAM v3 RNNT and E2E checkpoints share these exact frontend buffers.
    // Little-endian BF16: 320 window coefficients, then 64 × 161 mel-major weights.
    const FRONTEND: &'static [u8; 21248] = include_bytes!("features/gigaam_v3_frontend.bf16");

    fn decode_frontend_coefficients(bytes: &[u8]) -> Vec<f32> {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| f32::from_bits(u32::from(u16::from_le_bytes(*pair)) << 16))
            .collect()
    }

    fn checkpoint_mel_filterbank() -> Vec<f32> {
        Self::decode_frontend_coefficients(&Self::FRONTEND[super::N_FFT * 2..])
    }

    /// Convert a dense `[n_mels × n_freqs]` HTK filterbank into per-band sparse
    /// slices. Empty rows become a zero-weight single bin at index 0 so apply
    /// still has a well-defined band object (energy stays at the log floor).
    fn sparsify_mel_filterbank(
        filterbank: &[f32],
        n_mels: usize,
        n_freqs: usize,
    ) -> Vec<SparseMelBand> {
        debug_assert_eq!(filterbank.len(), n_mels * n_freqs);
        let mut bands = Vec::with_capacity(n_mels);
        for m in 0..n_mels {
            let row = &filterbank[m * n_freqs..(m + 1) * n_freqs];
            let first = row.iter().position(|&w| w != 0.0);
            let last = row.iter().rposition(|&w| w != 0.0);
            match (first, last) {
                (Some(start), Some(end)) => bands.push(SparseMelBand {
                    start,
                    weights: row[start..=end].to_vec(),
                }),
                _ => bands.push(SparseMelBand {
                    start: 0,
                    weights: vec![0.0],
                }),
            }
        }
        bands
    }

    /// Compute log-mel spectrogram from f32 audio samples.
    /// Returns features in shape [n_mels, num_frames] as a flat Vec.
    pub fn compute(&self, samples: &[f32]) -> (Vec<f32>, usize) {
        let buffers = MelBuffers {
            fft_input: &mut Vec::new(),
            power: &mut Vec::new(),
        };
        let mut output = Vec::new();
        let num_frames = self.compute_with_buffers(samples, buffers, &mut output);
        (output, num_frames)
    }

    /// Compute log-mel features for full frames only (center=false).
    pub(super) fn compute_with_buffers(
        &self,
        samples: &[f32],
        mut buffers: MelBuffers<'_>,
        output: &mut Vec<f32>,
    ) -> usize {
        let n_mels = self.mel_bands.len();
        if samples.len() < self.n_fft {
            output.resize(n_mels, 0.0);
            output.fill(0.0);
            return 1;
        }
        let num_frames = (samples.len() - self.n_fft) / self.hop_length + 1;
        output.resize(n_mels * num_frames, 0.0);
        buffers.prepare(self);

        // Select the log policy once, outside the per-frame loop.
        if self.author_frontend {
            self.compute_with_policy::<true>(samples, buffers, output)
        } else {
            self.compute_with_policy::<false>(samples, buffers, output)
        }
        num_frames
    }

    fn compute_with_policy<const AUTHOR: bool>(
        &self,
        samples: &[f32],
        mut buffers: MelBuffers<'_>,
        output: &mut [f32],
    ) {
        let num_frames = output.len() / self.mel_bands.len();
        let frames = samples.windows(self.n_fft).step_by(self.hop_length);
        for (frame_idx, frame) in frames.enumerate() {
            let power = buffers.spectrum(self, frame);
            for (m, band) in self.mel_bands.iter().enumerate() {
                let mut mel_energy: f32 = 0.0;
                for (i, &w) in band.weights.iter().enumerate() {
                    mel_energy += w * power[band.start + i];
                }
                output[m * num_frames + frame_idx] = if AUTHOR {
                    mel_energy.clamp(1e-9, 1e9).ln()
                } else {
                    mel_energy.max(1e-10).ln()
                };
            }
        }
    }
}

// Excluded under Miri: every test drives a real `rustfft` forward transform
// over 1 s / 200 ms buffers (dozens of FFTs per test). The FFT inner loops are
// orders of magnitude too slow under the Miri interpreter to finish in the
// nightly job's budget. These are numeric-correctness tests, not pointer /
// aliasing tests — they add nothing to Miri's UB signal and run natively on
// every `cargo test`. Documented coverage gap: the mel FFT path is not
// Miri-checked.
#[cfg(all(test, not(miri)))]
mod tests;

#[cfg(all(test, not(miri)))]
#[path = "features/tests/cache_probe.rs"]
mod cache_probe;
