//! Resolve and validate release source without creating tags or publishing.
use anyhow::{Result, ensure};
use gigastt_release_tools::{
    finish,
    source::{self, Dispatch},
};
use std::{fs, path::PathBuf};

fn run() -> Result<()> {
    let requested = std::env::var("COMBINED_V4")
        .unwrap_or_else(|_| "false".into())
        .to_lowercase();
    ensure!(
        matches!(requested.as_str(), "true" | "false"),
        "invalid combined_v4 authorization value"
    );
    let invocation = Dispatch::from_env()?;
    ensure!(
        requested != "true" || invocation.event == "workflow_dispatch",
        "combined v4 publication requires manual dispatch"
    );
    let selected = source::resolve(&std::env::var("RELEASE_TAG")?)?;
    let combined = source::combined_source(&selected.commit, &selected.tag, requested == "true")?;
    let fields = source::publication(&selected, &combined, &invocation)?;
    let metadata = invocation.metadata(&selected, &combined)?;
    let path = PathBuf::from(std::env::var("RELEASE_METADATA_PATH")?);
    fs::write(path, format!("{}\n", serde_json::to_string(&metadata)?))?;
    let outputs = fields
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect::<Vec<_>>();
    gigastt_release_tools::write_outputs(
        &PathBuf::from(std::env::var("GITHUB_OUTPUT")?),
        &outputs,
    )?;
    println!(
        "{}",
        serde_json::to_string(
            &fields
                .into_iter()
                .collect::<std::collections::BTreeMap<_, _>>()
        )?
    );
    Ok(())
}

fn main() {
    finish(run(), "release source validation failed");
}
