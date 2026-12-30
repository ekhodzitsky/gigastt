//! v4 CPU log-mel extraction with explicit oneMKL and Rust frontends.

use anyhow::{Context, Result, ensure};
use std::path::Path;

use super::V4FrameGrid;
use crate::inference::{HOP_LENGTH as HOP, N_FFT as WINDOW, N_MELS as MELS};
use crate::model::{
    PackAbi, QualifiedV4CtcPack, QualifiedV4CtcStreamingPack, QualifiedV4Pack,
    QualifiedV4StreamingPack,
};

mod fft320;
#[cfg(v4_mkl_runtime)]
mod mkl;

const BINS: usize = WINDOW / 2 + 1;
const MAX_SAMPLES: usize = 480_000;
const COEFFICIENTS: &[u8; 42496] = include_bytes!("frontend/gigaam_v4_frontend.f32le");

const BUFFER_GUARD: f32 = f32::from_bits(0x7fc0_a5a5);

struct AlignedFloats {
    storage: Vec<f32>,
    offset: usize,
    len: usize,
}
impl AlignedFloats {
    fn new(len: usize, value: f32) -> Result<Self> {
        // 16-float guards on both sides plus at most 15 floats for alignment.
        let capacity = len.checked_add(47).context("FFT buffer length overflow")?;
        let mut storage = Vec::new();
        storage
            .try_reserve_exact(capacity)
            .context("cannot allocate FFT buffer")?;
        storage.resize(capacity, BUFFER_GUARD);
        let alignment = storage[16..].as_ptr().align_offset(64);
        ensure!(alignment <= 15, "cannot align FFT buffer");
        let offset = 16 + alignment;
        let mut result = Self {
            storage,
            offset,
            len,
        };
        result.as_mut_slice().fill(value);
        Ok(result)
    }
    fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut self.storage[self.offset..self.offset + self.len]
    }
    fn as_slice(&self) -> &[f32] {
        &self.storage[self.offset..self.offset + self.len]
    }
    #[cfg(any(test, v4_mkl_runtime))]
    fn guards_intact(&self) -> bool {
        self.storage[..self.offset]
            .iter()
            .chain(&self.storage[self.offset + self.len..])
            .all(|value| value.to_bits() == BUFFER_GUARD.to_bits())
    }
}

fn log_energy(energy: f32) -> f32 {
    energy.clamp(1e-9, 1e9).ln()
}

pub(super) fn validate_pcm(samples: &[f32], valid_samples: usize) -> Result<V4FrameGrid> {
    ensure!(
        samples.len() <= MAX_SAMPLES,
        "v4 frontend supports at most 30 seconds per full-context buffer"
    );
    let grid = V4FrameGrid::new(samples.len(), valid_samples)?;
    ensure!(
        samples.iter().all(|x| x.is_finite()),
        "v4 PCM must be finite"
    );
    Ok(grid)
}

/// Log-mel tensor and explicit physical/valid geometry.
#[derive(Debug)]
pub struct V4Features {
    /// Float32 `[1,64,M]`, channel-major.
    pub values: Vec<f32>,
    /// Physical and valid lengths and full-context timestamps.
    pub grid: V4FrameGrid,
    #[cfg(test)]
    trace: FeatureTrace,
}

#[cfg(test)]
#[derive(Debug)]
struct FeatureTrace {
    windowed: Vec<f32>,
    spectrum: Vec<f32>,
    power: Vec<f32>,
    mel: Vec<f32>,
}

struct MelBand {
    start: usize,
    weights: Vec<f32>,
}

enum Fourier {
    Portable,
    #[cfg(v4_mkl_runtime)]
    Mkl(&'static mkl::MklRuntime),
}

/// Synchronous log-mel extraction for the verified v4 geometry.
pub struct V4Frontend {
    runtime: Fourier,
    window: Vec<f32>,
    bands: Vec<MelBand>,
}

impl V4Frontend {
    /// Select the acoustic frontend by the verified v4 ABI and an explicit
    /// trusted local oneMKL runtime directory. No download or fallback.
    pub fn from_pack(pack: &QualifiedV4Pack, runtime_dir: &Path) -> Result<Self> {
        match pack.descriptor().abi {
            PackAbi::V4RnntSplitV1 => {}
        }
        Self::with_mkl_dir(Some(runtime_dir))
    }

    /// Select the same verified author coefficient profile explicitly from
    /// a distinct qualified cached-streaming pack.
    pub fn from_streaming_pack(
        _pack: &QualifiedV4StreamingPack,
        runtime_dir: &Path,
    ) -> Result<Self> {
        Self::open(runtime_dir)
    }

    /// Use the same qualified acoustic coefficients with the pinned v4 CTC pack.
    pub fn from_ctc_pack(_pack: &QualifiedV4CtcPack, runtime_dir: &Path) -> Result<Self> {
        Self::open(runtime_dir)
    }

    /// Use the qualified shared coefficients with the separate cached CTC pack.
    pub fn from_ctc_streaming_pack(
        _pack: &QualifiedV4CtcStreamingPack,
        runtime_dir: &Path,
    ) -> Result<Self> {
        Self::open(runtime_dir)
    }

    // Both independently qualified profiles pin exactly these coefficients
    // and the same window, mel, FFT and accumulation semantics.
    pub(super) fn open(runtime_dir: &Path) -> Result<Self> {
        #[cfg(v4_mkl_runtime)]
        {
            Self::with_runtime(Fourier::Mkl(mkl::MklRuntime::open(runtime_dir)?))
        }
        #[cfg(not(v4_mkl_runtime))]
        anyhow::bail!(
            "oneMKL runtime at {} requires GNU/Linux x86-64",
            runtime_dir.display()
        )
    }

    /// Build the verified v4 acoustic frontend without a oneMKL runtime.
    pub fn portable() -> Result<Self> {
        Self::with_runtime(Fourier::Portable)
    }

    pub(super) fn with_mkl_dir(runtime_dir: Option<&Path>) -> Result<Self> {
        if let Some(runtime_dir) = runtime_dir {
            return Self::open(runtime_dir);
        }
        ensure!(
            cfg!(feature = "v4-portable"),
            "v4-mkl requires an explicit oneMKL runtime directory"
        );
        Self::portable()
    }

    fn with_runtime(runtime: Fourier) -> Result<Self> {
        let coeff: Vec<f32> = COEFFICIENTS
            .as_chunks::<4>()
            .0
            .iter()
            .map(|x| f32::from_le_bytes(*x))
            .collect();
        let window = coeff[..WINDOW].to_vec();
        let mut bands = Vec::with_capacity(MELS);
        for row in coeff[WINDOW..].as_chunks::<BINS>().0.iter() {
            let first = row
                .iter()
                .position(|&x| x != 0.0)
                .context("empty v4 mel band")?;
            let last = row
                .iter()
                .rposition(|&x| x != 0.0)
                .context("empty v4 mel band")?;
            bands.push(MelBand {
                start: first,
                weights: row[first..=last].to_vec(),
            });
        }
        ensure!(
            bands.len() == MELS && coeff.iter().all(|x| x.is_finite()),
            "invalid built-in v4 frontend coefficients"
        );
        Ok(Self {
            runtime,
            window,
            bands,
        })
    }

    /// Compute full-context features from finite 16 kHz mono float PCM.
    pub fn compute(&self, samples: &[f32]) -> Result<V4Features> {
        self.compute_padded(samples, samples.len())
    }

    /// Compute features on an explicitly padded buffer and preserve its
    /// separate valid prefix. No hidden resampling or padding occurs.
    pub fn compute_padded(&self, samples: &[f32], valid_samples: usize) -> Result<V4Features> {
        let grid = validate_pcm(samples, valid_samples)?;
        self.compute_on_grid(samples, grid)
    }

    pub(super) fn compute_on_grid(&self, samples: &[f32], grid: V4FrameGrid) -> Result<V4Features> {
        debug_assert_eq!(samples.len(), grid.physical_samples());
        let frames = grid.mel_frames();
        let (_input, spectrum) = self.transform(samples, frames)?;
        // This is the qualified Rust post-FFT arithmetic, independent of the
        // original v3 MelSpectrogram's coefficient and FFT policies.
        let bins = spectrum.as_slice().as_chunks::<2>().0;
        let power: Vec<f32> = bins.iter().map(|&[re, im]| re * re + im * im).collect();
        let mut values = vec![0.0_f32; MELS * frames];
        #[cfg(test)]
        let mut mel = values.clone();
        for (m, band) in self.bands.iter().enumerate() {
            for f in 0..frames {
                let mut energy = 0.0_f32;
                for (i, &weight) in band.weights.iter().enumerate() {
                    energy += weight * power[f * BINS + band.start + i];
                }
                #[cfg(test)]
                {
                    mel[m * frames + f] = energy;
                }
                values[m * frames + f] = log_energy(energy);
            }
        }
        ensure!(
            power.iter().all(|x| x.is_finite()) && values.iter().all(|x| x.is_finite()),
            "non-finite v4 log-mel features"
        );
        Ok(V4Features {
            values,
            grid,
            #[cfg(test)]
            trace: FeatureTrace {
                windowed: _input.as_slice().to_vec(),
                spectrum: spectrum.as_slice().to_vec(),
                power,
                mel,
            },
        })
    }

    fn transform(&self, samples: &[f32], frames: usize) -> Result<(AlignedFloats, AlignedFloats)> {
        let mut input = AlignedFloats::new(frames * WINDOW, 0.0)?;
        let mut spectrum = AlignedFloats::new(frames * BINS * 2, f32::NAN)?;
        for (frame, row) in input
            .as_mut_slice()
            .as_chunks_mut::<WINDOW>()
            .0
            .iter_mut()
            .enumerate()
        {
            let start = frame * HOP;
            for (i, value) in row.iter_mut().enumerate() {
                *value = samples[start + i] * self.window[i];
            }
        }
        match self.runtime {
            #[cfg(v4_mkl_runtime)]
            Fourier::Mkl(runtime) => runtime.forward(&mut input, &mut spectrum, frames)?,
            Fourier::Portable => {
                let rows = input.as_slice().as_chunks::<WINDOW>().0;
                let bins = spectrum.as_mut_slice().as_chunks_mut::<{ BINS * 2 }>().0;
                for (row, slot) in rows.iter().zip(bins) {
                    slot.copy_from_slice(fft320::fft(row).as_flattened());
                }
            }
        }
        Ok((input, spectrum))
    }
}

#[cfg(all(test, not(miri)))]
mod tests;
