//! Single-file input routing and rendering for the offline CLI.
use super::OfflineEngineArgs;
use crate::{TranscribeArgs, v4_cli::V4Selection};
use anyhow::{Context, Error, Result};
use gigastt_core::{
    error::GigasttError,
    export::ExportFormat,
    inference::{
        DiarizationOutcome, Engine, SessionTriplet, TranscribeRequest, TranscribeResult,
        TranscribeSource, audio, audio::TelephonyCodec,
    },
};
use same_file::Handle;
use std::fs;
use std::io::{ErrorKind::NotFound, Write, stdout};
use std::path::Path;
use std::sync::{Arc, OnceLock};

type RawCodec = (TelephonyCodec, u32);

pub(crate) async fn run_transcribe(
    mut args: TranscribeArgs,
    selection: Option<V4Selection>,
) -> Result<()> {
    if let Some(selection) = selection {
        return crate::v4_cli::transcribe(selection, args).await;
    }
    let file = args.file.as_str();
    let meta = fs::metadata(file).with_context(|| format!("Cannot access audio file: {file}"))?;
    anyhow::ensure!(!meta.is_dir(), "{file} is a directory. Pass an audio file.");
    let format = args.format.parse::<ExportFormat>()?;
    let opts = args.render.options();
    let output = args.output.take();
    let target = output.as_deref().filter(|_| meta.is_file());
    let input = target.map(|path| check_output(file, path)).transpose()?;
    let parse = |name| raw_codec(name, args.sample_rate);
    let raw = args.codec.as_deref().map(parse).transpose()?;
    let empty = meta.is_file() && meta.len() == 0;
    anyhow::ensure!(!empty, "{file} is empty. Pass a non-empty recording.");
    let rendered = format.render(&transcribe_file(args, raw).await?, &opts);
    if let Some(path) = output {
        write_output(&path, input, &rendered).with_context(|| format!("failed to write {path}"))?;
        tracing::info!("Wrote {format} export to {path}");
    } else {
        writeln!(stdout().lock(), "{rendered}").context("failed to write stdout")?;
    }
    Ok(())
}

async fn transcribe_file(args: TranscribeArgs, raw: Option<RawCodec>) -> Result<TranscribeResult> {
    let file = args.file.as_str();
    let windows = args.file_window_concurrency.max(1);
    let settings = OfflineEngineArgs {
        model: args.model,
        punctuation: args.punctuation,
        punct_model_dir: args.punct_model_dir,
        itn: args.itn,
        hotwords: args.hotwords,
        vad: args.vad,
        v4_gigaam_vad_model: args.v4_gigaam_vad_model,
        silero: args.silero,
        encoder_intra_threads: args.encoder_intra_threads,
        pool_size: windows,
    };
    let recipe = settings.into_recipe().with_file_window_concurrency(windows);
    let engine = recipe.load_offline_engine().await?;
    let mut guard = engine.pool_for_batch().checkout().await?;
    if let Some(codec) = raw {
        let samples = telephony_samples(file, codec)?;
        let request = TranscribeRequest::new(TranscribeSource::Samples(&samples));
        Ok(engine.transcribe_request(request, &mut guard)?)
    } else if args.stereo_speakers {
        stereo(&engine, file, &mut guard)
    } else if args.diarization {
        diarized(&engine, file, &mut guard)
    } else {
        Ok(engine.transcribe_file(file, &mut guard)?)
    }
}

fn raw_codec(name: &str, sample_rate: Option<u32>) -> Result<RawCodec> {
    let codec = TelephonyCodec::from_name(name)
        .with_context(|| format!("unsupported codec '{name}' (supported: pcmu, pcma, g722)"))?;
    let rate = sample_rate.context("--sample-rate is required with --codec")?;
    codec.validate_sample_rate(rate).map_err(Error::msg)?;
    Ok((codec, rate))
}

fn telephony_samples(file: &str, (codec, rate): RawCodec) -> Result<Vec<f32>> {
    let raw = fs::read(file).with_context(|| format!("Failed to open audio file: {file}"))?;
    let mut samples = audio::decode_telephony_raw(&raw, codec, rate)?;
    // Match the historical PCM16 WAV round trip. Passing the raw f32 values
    // directly changed 153 tokens on a nine-minute call.
    audio::quantize_wav_pcm16_in_place(&mut samples);
    Ok(samples)
}

fn stereo(engine: &Engine, file: &str, guard: &mut SessionTriplet) -> Result<TranscribeResult> {
    // Keep decoded channels only for this match so mono fallback can reopen the file without them.
    let reason = match audio::load_audio_channels(file)?.as_slice() {
        [] => "no channels",
        [_] => "mono audio",
        pair @ [_, _] if audio::is_dual_mono(pair) => "dual-mono audio",
        pair @ [_, _] => return Ok(engine.transcribe_channels(pair, guard)?),
        _ => "more than two channels",
    };
    tracing::warn!(
        "--stereo-speakers requested but {reason} detected; falling back to mono transcription"
    );
    Ok(engine.transcribe_file(file, guard)?)
}

fn diarized(engine: &Engine, file: &str, guard: &mut SessionTriplet) -> Result<TranscribeResult> {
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

#[derive(Debug)]
struct OutputGuard {
    source: String,
    audio: Handle,
    target: Option<Handle>,
}

fn check_output(file: &str, path: &str) -> Result<OutputGuard> {
    let audio = Handle::from_path(file).with_context(|| format!("Cannot open {file}"))?;
    let target = if Path::new(path).is_file() {
        let out = Handle::from_path(path)
            .or_else(|_| Handle::from_file(fs::File::options().write(true).open(path)?))
            .with_context(|| format!("Cannot inspect --output {path}"))?;
        anyhow::ensure!(out != audio, "--output {path} points to the input audio");
        Some(out)
    } else {
        None
    };
    Ok(OutputGuard {
        source: file.to_owned(),
        audio,
        target,
    })
}

fn write_output(path: &str, input: Option<OutputGuard>, text: &str) -> Result<()> {
    // Pin the destination before rechecking the input. A rename can remove its old name.
    let dest = fs::File::options().write(true).open(path);
    let reopened = input.as_ref().map(|guard| Handle::from_path(&guard.source));
    let current = match reopened.transpose() {
        Err(e) if e.kind() == NotFound => None,
        other => other?,
    };
    let mut out = match dest {
        Ok(file) => Handle::from_file(file)?,
        Err(e) if e.kind() == NotFound => {
            let mut tmp = tempfile::Builder::new();
            #[cfg(unix)]
            tmp.permissions(std::os::unix::fs::PermissionsExt::from_mode(0o666));
            let parent = Path::new(path).parent().context("missing output parent")?;
            let mut staged = tmp.prefix(".gigastt-").tempfile_in(parent)?;
            staged.write_all(text.as_bytes())?;
            staged.persist_noclobber(path)?;
            return Ok(());
        }
        Err(e) => return Err(e.into()),
    };
    if input.as_ref().is_some_and(|g| g.audio == out) || current.as_ref() == Some(&out) {
        anyhow::bail!("--output {path} points to the input audio");
    }
    if out.as_file().metadata()?.is_file() {
        if input.is_some_and(|g| g.target.as_ref() != Some(&out)) {
            anyhow::bail!("--output {path} changed during transcription");
        }
        out.as_file().set_len(0)?;
    }
    Ok(out.as_file_mut().write_all(text.as_bytes())?)
}

#[cfg(test)]
mod tests;
