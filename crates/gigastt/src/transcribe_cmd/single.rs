//! Single-file input routing and rendering for the offline CLI.
use super::{OfflineEngineArgs, render_opts};
use crate::{TranscribeArgs, v4_cli::V4Selection};
use anyhow::Context;
use gigastt_core::{
    error::GigasttError,
    export::{ExportFormat, RenderOpts},
    inference::{
        DiarizationOutcome, Engine, SessionTriplet, TranscribeRequest, TranscribeResult,
        TranscribeSource, audio,
    },
};
use std::fs;
use std::io::{Write, stdout};
use std::sync::{Arc, OnceLock};

pub(crate) async fn run_transcribe(
    mut args: TranscribeArgs,
    selection: Option<V4Selection>,
) -> anyhow::Result<()> {
    if let Some(selection) = selection {
        return crate::v4_cli::transcribe(selection, args).await;
    }
    let file = args.file.as_str();
    let meta = fs::metadata(file).with_context(|| format!("Cannot access audio file: {file}"))?;
    anyhow::ensure!(!meta.is_dir(), "{file} is a directory. Pass an audio file.");
    let format = args.format.parse::<ExportFormat>()?;
    let opts = render_opts(
        args.max_chars_per_line,
        args.max_words_per_line,
        args.word_timestamps,
    );
    let output = args.output.take();
    let result = transcribe_file(args).await?;
    write_result(&result, format, &opts, output.as_deref())
}

async fn transcribe_file(args: TranscribeArgs) -> anyhow::Result<TranscribeResult> {
    let file = args.file.as_str();
    let raw = args
        .codec
        .as_deref()
        .map(|name| raw_codec(name, args.sample_rate))
        .transpose()?;
    let concurrency = args.file_window_concurrency.max(1);
    let settings = OfflineEngineArgs {
        model: args.model,
        punctuation: args.punctuation,
        punct_model_dir: args.punct_model_dir,
        itn: args.itn,
        hotwords_file: args.hotwords_file,
        hotwords_default: args.hotwords_default,
        hotwords_boost: args.hotwords_boost,
        vad: args.vad,
        v4_gigaam_vad_model: args.v4_gigaam_vad_model,
        silero: args.silero,
        encoder_intra_threads: args.encoder_intra_threads,
        pool_size: concurrency,
    };
    let recipe = settings
        .into_recipe()
        .with_file_window_concurrency(concurrency);
    let engine = recipe.load_offline_engine().await?;
    let mut guard = engine.pool_for_batch().checkout().await?;
    if let Some(codec) = raw {
        let samples = telephony_samples(file, codec)?;
        let request = TranscribeRequest::new(TranscribeSource::Samples(&samples));
        Ok(engine.transcribe_request(request, &mut guard)?)
    } else if args.stereo_speakers {
        transcribe_stereo(&engine, file, &mut guard)
    } else if args.diarization {
        transcribe_diarized(&engine, file, &mut guard)
    } else {
        Ok(engine.transcribe_file(file, &mut guard)?)
    }
}

fn raw_codec(name: &str, sample_rate: Option<u32>) -> anyhow::Result<(audio::TelephonyCodec, u32)> {
    let codec = audio::TelephonyCodec::from_name(name).ok_or_else(|| {
        anyhow::anyhow!("unsupported codec '{name}' (supported: pcmu, pcma, g722)")
    })?;
    let rate = sample_rate.context("--sample-rate is required with --codec")?;
    codec
        .validate_sample_rate(rate)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    Ok((codec, rate))
}

fn telephony_samples(
    file: &str,
    (codec, rate): (audio::TelephonyCodec, u32),
) -> anyhow::Result<Vec<f32>> {
    let raw = fs::read(file).with_context(|| format!("Failed to open audio file: {file}"))?;
    let mut samples = audio::decode_telephony_raw(&raw, codec, rate)?;
    // Match the historical PCM16 WAV round trip. Passing the raw f32 values
    // directly changed 153 tokens on a nine-minute call.
    audio::quantize_wav_pcm16_in_place(&mut samples);
    Ok(samples)
}

fn transcribe_stereo(
    engine: &Engine,
    file: &str,
    guard: &mut SessionTriplet,
) -> anyhow::Result<TranscribeResult> {
    let channels = audio::load_audio_channels(file)?;
    let reason = match channels.len() {
        0 => "no channels",
        1 => "mono audio",
        2 if audio::is_dual_mono(&channels) => "dual-mono audio",
        2 => return Ok(engine.transcribe_channels(&channels, guard)?),
        _ => "more than two channels",
    };
    tracing::warn!(
        "--stereo-speakers requested but {reason} detected; falling back to mono transcription"
    );
    Ok(engine.transcribe_file(file, guard)?)
}

fn transcribe_diarized(
    engine: &Engine,
    file: &str,
    guard: &mut SessionTriplet,
) -> anyhow::Result<TranscribeResult> {
    let outcome = Arc::new(OnceLock::new());
    let request = TranscribeRequest::new(TranscribeSource::Path(file))
        .with_diarization(true)
        .with_diarization_outcome(Some(outcome.clone()));
    let result = engine.transcribe_request(request, guard)?;
    require_diarization(outcome.get().copied())?;
    Ok(result)
}

fn require_diarization(outcome: Option<DiarizationOutcome>) -> Result<(), GigasttError> {
    match outcome {
        Some(DiarizationOutcome::Applied) => Ok(()),
        Some(DiarizationOutcome::NoSpeakerModel) => Err(GigasttError::InvalidInput {
            message:
                "speaker model unavailable: install wespeaker_resnet34.onnx in the model directory"
                    .into(),
        }),
        Some(DiarizationOutcome::DurationCeiling {
            input_secs,
            ceiling_secs,
        }) => Err(GigasttError::AudioTooLong {
            observed_secs: input_secs,
            limit_secs: ceiling_secs,
        }),
        _ => Err(GigasttError::Inference {
            source: "speaker diarization failed".into(),
        }),
    }
}

/// Propagate write errors even when a downstream reader closes the pipe early.
fn write_result(
    result: &TranscribeResult,
    format: ExportFormat,
    opts: &RenderOpts,
    output: Option<&str>,
) -> anyhow::Result<()> {
    let rendered = format.render(result, opts);
    if let Some(path) = output {
        fs::write(path, rendered).with_context(|| format!("failed to write {path}"))?;
        tracing::info!("Wrote {format} export to {path}");
    } else {
        writeln!(stdout().lock(), "{rendered}").context("failed to write stdout")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
