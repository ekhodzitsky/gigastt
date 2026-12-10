//! Select Android source using the same tag/version rules as desktop releases.
use anyhow::Result;
use gigastt_release_tools::{finish, source};
use std::path::PathBuf;

fn run() -> Result<()> {
    let tag = std::env::var("RELEASE_TAG").unwrap_or_default();
    let publish = std::env::var("ANDROID_PUBLISH").as_deref() == Ok("true");
    let dispatch = std::env::var("GITHUB_SHA").ok();
    let selected = source::android(&tag, publish, dispatch.as_deref())?;
    selected.write_outputs(&PathBuf::from(std::env::var("GITHUB_OUTPUT")?))?;
    println!(
        "Android source: {} (version {})",
        selected.commit, selected.version
    );
    Ok(())
}

fn main() {
    finish(run(), "Android source validation failed");
}
