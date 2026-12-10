//! Shared command-line verification and source checkout asset lookup.

use crate::model_pack::{
    digest::expected_digest,
    filesystem::{Signature, Verification, ensure_verifier},
};
use clap::{Args, CommandFactory, error::ErrorKind};
use std::path::PathBuf;

#[derive(Args)]
pub struct SignatureArgs {
    #[arg(long, requires = "public_key")]
    signature: Option<PathBuf>,
    #[arg(long, requires = "signature")]
    public_key: Option<PathBuf>,
}

impl SignatureArgs {
    pub fn validate<T: CommandFactory>(self) -> Option<Signature> {
        let pair = Signature::paired(self.signature, self.public_key)
            .unwrap_or_else(|error| argument_error::<T>(&error.to_string()));
        if let Err(error) = ensure_verifier(pair.as_ref()) {
            argument_error::<T>(&error.to_string());
        }
        pair
    }
}

pub fn argument_error<T: CommandFactory>(message: &str) -> ! {
    T::command().error(ErrorKind::InvalidValue, message).exit()
}

pub fn parse_digest(value: &str) -> Result<String, String> {
    expected_digest(value).map_err(|error| error.to_string())
}

pub fn installer_root() -> PathBuf {
    let manifest = std::env::var_os("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")));
    let adjacent = manifest.join("installer");
    if adjacent.is_dir() {
        adjacent
    } else {
        manifest.join("../../../crates/gigastt/installer")
    }
}

pub fn verification<'a>(sha256: &'a str, signature: &'a Option<Signature>) -> Verification<'a> {
    Verification {
        sha256,
        signature: signature.as_ref(),
    }
}
