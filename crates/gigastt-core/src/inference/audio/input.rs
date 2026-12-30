//! Container fallback after the caller's WAVE and AAC probes.
use anyhow::{Context, Result};
use bytes::Bytes;
use symphonia::core::{
    formats::{FormatOptions, FormatReader, probe::Hint},
    io::MediaSourceStream,
    meta::MetadataOptions,
};

#[cfg(not(feature = "legacy-webm-opus"))]
use super::unlace::{self, UnlaceSource};
use super::{check_decode_abort, decode::BytesMediaSource};

pub(super) type Abort<'a> = Option<&'a (dyn Fn() -> bool + Sync)>;

pub(super) enum Input<'a> {
    Path(&'a str),
    Bytes(Bytes),
}

pub(super) enum Container {
    Packets(Box<dyn FormatReader>),
    #[cfg(not(feature = "legacy-webm-opus"))]
    Unlace(Box<UnlaceSource>),
}

impl Input<'_> {
    pub(super) fn probe(self, limit: Option<f64>, abort: Abort<'_>) -> Result<Container> {
        #[cfg(feature = "legacy-webm-opus")]
        let _ = limit;
        #[cfg(not(feature = "legacy-webm-opus"))]
        let unidentified = {
            let probe = match &self {
                Self::Path(path) => UnlaceSource::probe(std::fs::File::open(path)?, limit),
                Self::Bytes(data) => UnlaceSource::probe(std::io::Cursor::new(data.clone()), limit),
            };
            match probe {
                Ok(Some(stream)) => return Ok(Container::Unlace(Box::new(stream))),
                Ok(None) => None,
                Err(error) if error.is::<unlace::CodecIdentificationError>() => Some(error),
                Err(error) => return Err(error),
            }
        };
        let format = self.probe_format(abort)?;
        #[cfg(not(feature = "legacy-webm-opus"))]
        unlace::require_non_opus_after_identification_error(&*format, unidentified)?;
        Ok(Container::Packets(format))
    }

    pub(super) fn probe_format(self, abort: Abort<'_>) -> Result<Box<dyn FormatReader>> {
        let mut hint = Hint::new();
        let mss = match self {
            Self::Path(path) => {
                let file = std::fs::File::open(path)
                    .with_context(|| format!("Failed to open audio file: {path}"))?;
                if let Some(ext) = std::path::Path::new(path)
                    .extension()
                    .and_then(|e| e.to_str())
                {
                    hint.with_extension(ext);
                }
                MediaSourceStream::new(Box::new(file), Default::default())
            }
            Self::Bytes(data) => {
                MediaSourceStream::new(Box::new(BytesMediaSource::new(data)), Default::default())
            }
        };
        let format = symphonia::default::get_probe()
            .probe(
                &hint,
                mss,
                FormatOptions::default(),
                MetadataOptions::default(),
            )
            .context("Unsupported audio format")?;
        check_decode_abort(abort)?;
        Ok(format)
    }
}
