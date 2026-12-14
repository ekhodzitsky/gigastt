//! Build the three speaker tests as an integration target in owned worktrees.
//! Only item visibility changes in the library. Model tests and their golden
//! fixture stay at their original paths, and no product API is exported in Git.
use anyhow::{Context, Result, ensure};
use std::{fs, io::Write, path::Path};

const DRIVER: &str = r#"
use gigastt_core::{model, runtime};

#[path = "../src/inference"]
mod inference {
    pub use gigastt_core::inference::audio;
    mod diarization {
        use gigastt_core::inference::diarization::*;
        use parking_lot::Mutex;
        use polyvoice::pipeline::LegacyPipeline;
        use polyvoice::streaming::StreamingPipeline;
        use polyvoice::{ClusterConfig, DiarizationConfig as DiaConfig, Embedder,
            EmbedderError, EnergyVad, FbankOnnxExtractor, VadConfig};
        use std::{path::{Path, PathBuf}, sync::Arc};

        mod model_tests;
        mod revision_probe {
"#;

fn expose(root: &Path, file: &str, declarations: &[&str]) -> Result<()> {
    let path = root.join(file);
    ensure!(path.canonicalize()? == path, "unexpected link in {file}");
    let mut text = fs::read_to_string(&path)?;
    for item in declarations {
        let marker = format!("\n{item}");
        ensure!(
            text.matches(&marker).count() == 1,
            "unexpected {file} declaration: {item}"
        );
        let name = item.strip_prefix("pub(crate) ").unwrap_or(item);
        text = text.replacen(&marker, &format!("\npub {name}"), 1);
    }
    fs::write(path, text)?;
    Ok(())
}

pub(super) fn driver(harness: &[u8]) -> Vec<u8> {
    [DRIVER.as_bytes(), harness, b"\n        }\n    }\n}\n"].concat()
}

pub(super) fn inject(source: &Path, harness: &[u8]) -> Result<()> {
    let core = source.canonicalize()?.join("crates/gigastt-core");
    let tests = core.join("tests");
    ensure!(
        tests.canonicalize()? == tests,
        "invalid speaker test directory"
    );
    let mut file = fs::File::create_new(tests.join("speaker_revision.rs"))?;
    let root = core.join("src");
    expose(&root, "lib.rs", &["pub(crate) mod runtime;"])?;
    expose(
        &root,
        "runtime/ort/factory.rs",
        &["pub(crate) fn shared_environment()"],
    )?;
    expose(&root, "inference/mod.rs", &["mod diarization;"])?;
    expose(
        &root,
        "inference/diarization/speaker.rs",
        &["pub(crate) struct SpeakerEmbedder {"],
    )?;
    expose(
        &root,
        "inference/diarization.rs",
        &[
            "pub(crate) fn load_speaker_encoder(",
            "pub(crate) const SPEAKER_EMBEDDING_DIM:",
            "const SPEAKER_POOL_SIZE:",
        ],
    )?;
    file.write_all(harness)
        .context("write dedicated speaker probe")
}
