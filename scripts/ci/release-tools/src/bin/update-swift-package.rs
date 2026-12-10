//! Update the committed Swift manifest using verified release workflow outputs.
use anyhow::Result;
use gigastt_release_tools::{finish, swift_package};
use std::path::Path;

fn run() -> Result<()> {
    let url = std::env::var("ASSET_URL")?;
    let checksum = std::env::var("CHECKSUM")?;
    swift_package::update(Path::new("packaging/swift/Package.swift"), &url, &checksum)?;
    println!("url -> {url}");
    println!("checksum -> {checksum}");
    Ok(())
}

fn main() {
    finish(run(), "Swift manifest update failed");
}
