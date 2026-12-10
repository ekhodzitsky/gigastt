//! Verify and stage only pinned model/audio inputs using the existing downloader.

use crate::{
    CASES, Config, HEADS, commands, digest, field, hex_sha, integer, object, resolve_path, wav,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Map, Value};
use std::{
    env, fs,
    io::{self, Write},
    path::Path,
};

fn safe_name(value: &str) -> bool {
    !value.is_empty() && value != "." && value != ".." && !value.contains(['/', '\\'])
}

/// Verify exact pinned model bytes (not presence alone).
pub fn verify_model_file(path: &Path, checksum: &str, label: &str) -> Result<()> {
    ensure!(path.is_file(), "missing model file: {label}");
    ensure!(
        hex_sha(checksum, 64) && digest(path)? == checksum,
        "unpinned model: {label}"
    );
    Ok(())
}

fn require_no_manifest(directory: &Path, head: &str) -> Result<()> {
    match fs::symlink_metadata(directory.join("manifest.toml")) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
        Ok(_) => anyhow::bail!("manifest present: {head}/manifest.toml"),
    }
}

pub fn verify_model_files(config: &Config, source: &Path, stage: Option<&Path>) -> Result<()> {
    for head in HEADS {
        if let Some(destination) = stage {
            fs::create_dir(destination.join(head))?;
        }
        let pins = object(field(field(&config.assets, "models")?, head)?)?;
        for (name, hash) in pins {
            ensure!(safe_name(name), "invalid model pin name");
            let checksum = hash.as_str().context("invalid model pin")?;
            let model = source.join(head).join(name);
            verify_model_file(&model, checksum, &format!("{head}/{name}"))?;
            if let Some(destination) = stage {
                fs::copy(&model, destination.join(head).join(name))?;
            }
        }
    }
    Ok(())
}

fn check_cache(config: &Config, cache: &Path) -> Result<()> {
    for head in HEADS {
        require_no_manifest(&cache.join(head), head)?;
    }
    verify_model_files(config, cache, None)
}

/// Keep downloader invocation testable without any model/network dependency.
pub fn provision_with(
    config: &Config,
    cache: &Path,
    mut download: impl FnMut(&[&str]) -> Result<()>,
) -> Result<()> {
    let cache = resolve_path(cache)?;
    match check_cache(config, &cache) {
        Ok(()) => {
            println!("Verified both pinned ASR heads from the cache; downloader skipped.");
            io::stdout().flush()?;
            return Ok(());
        }
        Err(error) => println!("ASR model cache needs provisioning: {error}"),
    }
    io::stdout().flush()?;
    for head in HEADS {
        let model_dir = cache.join(head);
        download(&[
            "cargo",
            "run",
            "--locked",
            "-p",
            "gigastt",
            "--",
            "download",
            "--model-variant",
            head,
            "--model-dir",
            model_dir.to_str().context("invalid model path")?,
            "--skip-diarization",
        ])?;
    }
    verify_model_files(config, &cache, None)?;
    println!("Verified both pinned ASR heads after provisioning.");
    io::stdout().flush()?;
    Ok(())
}

pub fn provision_models(config: &Config, cache: &Path) -> Result<()> {
    provision_with(config, cache, |args| commands::run(&config.root, args))
}

pub fn prepare_assets(
    config: &Config,
    models: &Path,
    audio: &Path,
    source: Option<&Path>,
) -> Result<()> {
    let source = source
        .filter(|path| !path.as_os_str().is_empty())
        .context("set GIGASTT_ASR_MODELS to a directory containing rnnt/ and e2e_rnnt/")?;
    verify_model_files(config, source, Some(models))?;
    prepare_audio(config, audio)
}

pub fn configured_model_source() -> Option<std::path::PathBuf> {
    env::var_os("GIGASTT_ASR_MODELS").map(std::path::PathBuf::from)
}

pub fn prepare_audio(config: &Config, audio: &Path) -> Result<()> {
    fs::create_dir(audio)?;
    let mut frames = Vec::new();
    let silence = usize::try_from(integer(field(&config.assets, "silence_frames")?)?)?
        .checked_mul(2)
        .context("invalid silence length")?;
    for (name, checksum) in object(field(&config.assets, "audio")?)? {
        ensure!(safe_name(name), "invalid audio pin name");
        let source = config.root.join("crates/gigastt/tests/fixtures").join(name);
        let expected = checksum.as_str().context("invalid audio checksum")?;
        ensure!(
            hex_sha(expected, 64) && digest(&source)? == expected,
            "unpinned audio: {name}"
        );
        fs::copy(&source, audio.join(name))?;
        let bytes = fs::read(source)?;
        frames.extend_from_slice(wav::pcm_frames(&bytes)?);
        frames.resize(
            frames
                .len()
                .checked_add(silence)
                .context("invalid audio length")?,
            0,
        );
    }
    let repeats = usize::try_from(integer(field(&config.assets, "long_repeats")?)?)?;
    fs::write(
        audio.join("long.wav"),
        wav::encode_pcm(&frames.repeat(repeats))?,
    )?;
    Ok(())
}

pub fn audio_hashes(audio: &Path) -> Result<Value> {
    let mut hashes = Map::new();
    for name in CASES {
        hashes.insert(name.to_owned(), Value::String(digest(&audio.join(name))?));
    }
    Ok(Value::Object(hashes))
}

pub fn pinned_audio_hashes(config: &Config) -> Result<Value> {
    let mut hashes = Map::new();
    for (name, details) in object(field(&config.assets, "workload")?)? {
        hashes.insert(name.to_owned(), field(details, "sha256")?.clone());
    }
    Ok(Value::Object(hashes))
}
