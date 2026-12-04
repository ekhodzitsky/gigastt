//! Emit the exact synthetic warmup input using the pinned production frontend.

use std::env;
use std::fs::OpenOptions;
use std::io::{self, Write};
use std::path::PathBuf;

// The runner extracts the unchanged production source. This binary only calls
// its legacy frontend, leaving the separate author frontend unused.
#[allow(dead_code)]
mod features;

const N_FFT: usize = 320;
const HOP_LENGTH: usize = 160;
const N_MELS: usize = 64;

fn main() -> io::Result<()> {
    let output = env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "missing output directory"))?;
    let (features, frames) = features::MelSpectrogram::new().compute(&[0.0_f32; 16_000]);
    if frames != 99 || features.len() != N_MELS * frames {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unexpected legacy warmup tensor shape",
        ));
    }

    let mut mel = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(output.join("warmup-mel.f32le"))?;
    let bytes: Vec<u8> = features.into_iter().flat_map(f32::to_le_bytes).collect();
    mel.write_all(&bytes)?;

    let mut length = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(output.join("warmup-length.i64le"))?;
    let frames = i64::try_from(frames).map_err(io::Error::other)?;
    length.write_all(&frames.to_le_bytes())
}
