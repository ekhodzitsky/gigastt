//! Private G.711 PCM equivalence and supporting resampler phase observations.

use anyhow::{Context, Result, ensure};
use bytes::Bytes;
use gigastt_core::inference::audio::{
    SampleRate, TelephonyCodec, decode_audio_bytes_shared, decode_telephony_raw,
    resample_with_cache,
};
use std::{env, fs, hint::black_box, io::Write, path::Path, time::Instant};

fn write_pcm(directory: &Path, name: &str, pcm: &[f32]) -> Result<()> {
    ensure!(!pcm.is_empty(), "empty PCM for {name}");
    let mut output = std::io::BufWriter::new(fs::File::create(directory.join(name))?);
    for &sample in pcm {
        ensure!(sample.is_finite(), "nonfinite sample for {name}");
        output.write_all(&sample.to_le_bytes())?;
    }
    output.flush()?;
    Ok(())
}

fn phase(name: &str, payload: &[u8]) -> Result<()> {
    const ITERATIONS: usize = 128;
    let source = decode_telephony_raw(payload, TelephonyCodec::Pcmu, 16_000)?;
    ensure!(
        source.len() == 24_000,
        "phase fixture must produce 24,000 source samples"
    );
    let from = SampleRate(8_000);
    let to = SampleRate(16_000);
    let mut cached = None;
    let mut output = Vec::new();
    resample_with_cache(source.clone(), from, to, &mut cached, &mut output)?;
    let mut elapsed = 0u128;
    for _ in 0..ITERATIONS {
        // Input preparation is outside timing in both resampler phases.
        let input = (name != "decode_only").then(|| source.clone());
        let start = Instant::now();
        match name {
            "decode_only" => {
                // 16 kHz bypasses rate conversion while retaining codec and public route.
                black_box(decode_telephony_raw(
                    black_box(payload),
                    TelephonyCodec::Pcmu,
                    16_000,
                )?);
            }
            "fresh_resampler" => {
                let mut scratch = Vec::new();
                resample_with_cache(
                    black_box(input.context("missing phase source")?),
                    from,
                    to,
                    &mut None,
                    &mut scratch,
                )?;
                black_box(scratch);
            }
            "cached_resampler" => {
                resample_with_cache(
                    black_box(input.context("missing phase source")?),
                    from,
                    to,
                    &mut cached,
                    &mut output,
                )?;
                black_box(&output);
            }
            _ => anyhow::bail!("unknown phase {name}"),
        }
        elapsed += start.elapsed().as_nanos();
    }
    println!("{}", elapsed as f64 / ITERATIONS as f64);
    Ok(())
}

fn main() -> Result<()> {
    let [_, mode, directory] = env::args()
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| anyhow::anyhow!("expected MODE and FIXTURE_DIRECTORY"))?;
    let directory = Path::new(&directory);
    let raw_pc_mu = fs::read(directory.join("mulaw.ulaw")).context("read frozen raw PCMU")?;
    if mode != "pcm" {
        return phase(&mode, &raw_pc_mu);
    }
    for name in ["alaw.wav", "mulaw.wav"] {
        let pcm = decode_audio_bytes_shared(Bytes::from(fs::read(directory.join(name))?))?;
        write_pcm(directory, &format!("{name}.f32le"), &pcm)?;
    }
    let pcm = decode_telephony_raw(&raw_pc_mu, TelephonyCodec::Pcmu, 8_000)?;
    write_pcm(directory, "pcmu.f32le", &pcm)
}
