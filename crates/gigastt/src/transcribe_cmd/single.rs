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
use std::io::{Write, stdout};
use std::sync::{Arc, OnceLock};

pub(crate) async fn run_transcribe(
    args: TranscribeArgs,
    selection: Option<V4Selection>,
) -> anyhow::Result<()> {
    if let Some(selection) = selection {
        return crate::v4_cli::transcribe(selection, args).await;
    }
    let engine = OfflineEngineArgs {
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
        pool_size: args.file_window_concurrency.max(1),
    };
    let input = FileInput {
        file: &args.file,
        codec: args.codec.as_deref(),
        sample_rate: args.sample_rate,
        stereo_speakers: args.stereo_speakers,
        diarization: args.diarization,
    };
    let result = input.transcribe(engine).await?;
    let opts = render_opts(
        args.max_chars_per_line,
        args.max_words_per_line,
        args.word_timestamps,
    );
    write_result(&result, &args.format, &opts, args.output.as_deref())
}

struct FileInput<'a> {
    file: &'a str,
    codec: Option<&'a str>,
    sample_rate: Option<u32>,
    stereo_speakers: bool,
    diarization: bool,
}

impl FileInput<'_> {
    async fn transcribe(&self, args: OfflineEngineArgs) -> anyhow::Result<TranscribeResult> {
        let file = self.file;
        let meta =
            std::fs::metadata(file).with_context(|| format!("Cannot access audio file: {file}"))?;
        anyhow::ensure!(!meta.is_dir(), "{file} is a directory. Pass an audio file.");
        // Long files can borrow extra triplets from the same pool for overlapping windows.
        let concurrency = args.pool_size;
        let recipe = args.into_recipe().with_file_window_concurrency(concurrency);
        let engine = recipe.load_offline_engine().await?;
        let mut guard = engine.pool_for_batch().checkout().await?;
        if let Some(codec) = self.codec {
            let samples = telephony_samples(file, codec, self.sample_rate)?;
            let request = TranscribeRequest::new(TranscribeSource::Samples(&samples));
            Ok(engine.transcribe_request(request, &mut guard)?)
        } else if self.stereo_speakers {
            transcribe_stereo(&engine, file, &mut guard)
        } else if self.diarization {
            transcribe_diarized(&engine, file, &mut guard)
        } else {
            Ok(engine.transcribe_file(file, &mut guard)?)
        }
    }
}

fn telephony_samples(file: &str, name: &str, sample_rate: Option<u32>) -> anyhow::Result<Vec<f32>> {
    let codec = audio::TelephonyCodec::from_name(name).ok_or_else(|| {
        anyhow::anyhow!("unsupported codec '{name}' (supported: pcmu, pcma, g722)")
    })?;
    let rate = sample_rate.context("--sample-rate is required with --codec")?;
    codec
        .validate_sample_rate(rate)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let raw = std::fs::read(file).with_context(|| format!("Failed to open audio file: {file}"))?;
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
    format: &str,
    opts: &RenderOpts,
    output: Option<&str>,
) -> anyhow::Result<()> {
    let format = format.parse::<ExportFormat>().map_err(anyhow::Error::msg)?;
    let rendered = format.render(result, opts);
    if let Some(path) = output {
        std::fs::write(path, rendered).with_context(|| format!("failed to write {path}"))?;
        tracing::info!("Wrote {format} export to {path}");
    } else {
        writeln!(stdout().lock(), "{rendered}").context("failed to write stdout")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
