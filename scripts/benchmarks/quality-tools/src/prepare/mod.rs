//! Restore frozen, SHA-256-verified long-form audio, batching missing row metadata.
mod network;
pub use network::{Attempt, Fetch, Network, open_with_retry};

use crate::{
    checked_audio,
    wav::{self, Layout},
};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs, io,
    path::{Path, PathBuf},
};

#[derive(Deserialize)]
pub struct Manifest {
    pub samples: Vec<Sample>,
}

#[derive(Deserialize)]
pub struct Sample {
    pub id: String,
    pub file: PathBuf,
    pub sha256: String,
    #[serde(default)]
    pub reference: String,
    #[serde(default)]
    pub seconds: Option<f64>,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub dataset: Option<String>,
    #[serde(default)]
    pub episode: Option<Value>,
    #[serde(default)]
    pub rate: Option<u32>,
    #[serde(default)]
    pub channels: Option<u16>,
    #[serde(default)]
    pub modes: Option<Vec<String>>,
    #[serde(default)]
    pub parts: Option<Vec<Part>>,
}

#[derive(Deserialize)]
pub struct Part {
    pub row: u64,
    #[serde(default)]
    pub file: Option<String>,
    pub reference: String,
    pub sha256: String,
}

impl Sample {
    pub fn layout(&self) -> Layout {
        Layout {
            rate: self.rate.unwrap_or(16_000),
            channels: self.channels.unwrap_or(1),
        }
    }
}

pub fn prepare(audio: &Path, manifest: &Manifest, fetcher: &mut impl Fetch) -> Result<()> {
    fs::create_dir_all(audio)?;
    let parts_dir = audio.join("ruls-parts");
    fs::create_dir_all(&parts_dir)?;
    for sample in &manifest.samples {
        let path = audio.join(&sample.file);
        if !path.exists() {
            if let Some(parts) = &sample.parts {
                prepare_parts(sample, parts, &parts_dir, fetcher)?;
                assemble(sample, parts, &parts_dir, &path)?;
            } else {
                fetch(
                    fetcher,
                    sample.source.as_deref().context("sample source missing")?,
                    &path,
                )?;
            }
        }
        checked_audio(&path, &sample.sha256)?;
        println!("{} verified", sample.id);
    }
    Ok(())
}

fn part_path(sample: &Sample, part: &Part, directory: &Path) -> Result<PathBuf> {
    let name = part
        .file
        .clone()
        .unwrap_or_else(|| format!("{}-{:04}.wav", sample.id, part.row));
    Ok(directory.join(Path::new(&name).file_name().context("part name")?))
}

fn dataset_fields(sample: &Sample) -> Result<(&str, &str, &str)> {
    let dataset = sample
        .dataset
        .as_deref()
        .unwrap_or("istupakov/russian_librispeech");
    let (split, text) = match dataset {
        "istupakov/russian_librispeech" => ("test", "text"),
        "bond005/podlodka_speech" => ("train", "transcription"),
        _ => anyhow::bail!("unknown corpus dataset {dataset}"),
    };
    Ok((dataset, split, text))
}

fn prepare_parts(
    sample: &Sample,
    parts: &[Part],
    directory: &Path,
    fetcher: &mut impl Fetch,
) -> Result<()> {
    let (dataset, split, field) = dataset_fields(sample)?;
    let paths: Vec<_> = parts
        .iter()
        .map(|part| part_path(sample, part, directory))
        .collect::<Result<_>>()?;
    let missing: Vec<_> = parts
        .iter()
        .zip(&paths)
        .filter(|(_, path)| !path.exists())
        .map(|(part, _)| part.row)
        .collect();
    let rows = metadata_rows(fetcher, (dataset, split), &missing)?;
    for (part, path) in parts.iter().zip(paths) {
        if !path.exists() {
            let row = rows.get(&part.row).context("missing corpus row")?;
            let url = verified_url(sample, part, row, field)?;
            fetch(fetcher, url, &path)?;
        }
        checked_audio(&path, &part.sha256)?;
    }
    Ok(())
}

fn metadata_rows(
    fetcher: &mut impl Fetch,
    dataset: (&str, &str),
    missing: &[u64],
) -> Result<BTreeMap<u64, Value>> {
    if missing.is_empty() {
        return Ok(BTreeMap::new());
    }
    let (dataset, split) = dataset;
    let offset = *missing.iter().min().context("minimum row")?;
    let length = missing.iter().max().context("maximum row")? - offset + 1;
    ensure!(length <= 100, "corpus parts exceed the rows API page size");
    let url = format!(
        "https://datasets-server.huggingface.co/rows?dataset={dataset}&config=default&split={split}&offset={offset}&length={length}"
    );
    let metadata: Value = serde_json::from_reader(fetcher.get(&url)?)?;
    let rows = metadata["rows"].as_array().context("metadata rows")?;
    rows.iter()
        .map(|item| {
            Ok((
                item["row_idx"].as_u64().context("row index")?,
                item["row"].clone(),
            ))
        })
        .collect()
}

fn verified_url<'a>(sample: &Sample, part: &Part, row: &'a Value, field: &str) -> Result<&'a str> {
    if let Some(file) = &part.file {
        ensure!(row["audio_filepath"] == *file, "part filename differs");
    }
    if let Some(episode) = &sample.episode {
        ensure!(row["episode"] == *episode, "part episode differs");
    }
    ensure!(row[field] == part.reference, "part transcript differs");
    row["audio"][0]["src"]
        .as_str()
        .context("missing source URL")
}

fn assemble(sample: &Sample, parts: &[Part], directory: &Path, output: &Path) -> Result<()> {
    let layout = sample.layout();
    let mut chunks = Vec::new();
    for part in parts {
        let path = part_path(sample, part, directory)?;
        chunks.extend_from_slice(&wav::pcm(&path, layout)?);
    }
    wav::write(output, &chunks, layout)
}

fn fetch(fetcher: &mut impl Fetch, url: &str, path: &Path) -> Result<()> {
    let mut input = fetcher.get(url)?;
    let temporary = path.with_extension("partial");
    let mut output = fs::File::create(&temporary)?;
    io::copy(&mut input, &mut output)?;
    drop(output);
    fs::rename(temporary, path)?;
    Ok(())
}
