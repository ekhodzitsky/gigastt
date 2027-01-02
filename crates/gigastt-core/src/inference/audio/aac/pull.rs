//! Bounded synchronous M4A pull, preserving the existing logical batch cadence.
use anyhow::Result;
use syom::{AacError, M4aSeek};

use super::super::pcm_source::ChannelSelect;
use super::{AacBlock, input::Reader, map_aac, stream_options};

pub(super) struct Pull {
    source: M4aSeek<Reader>,
    channel: ChannelSelect,
    finished: bool,
}

/// The caller has already classified a bare, seekable M4A prefix.
pub(super) fn try_open(
    input: &mut Reader,
    channel: ChannelSelect,
    max_audio_secs: Option<f64>,
) -> Result<Option<Pull>> {
    let candidate = input.clone_for_pull()?;
    match M4aSeek::open(candidate, stream_options(max_audio_secs)) {
        Ok(source) => Ok(Some(Pull {
            source,
            channel,
            finished: false,
        })),
        Err(AacError::Unsupported(_)) => {
            // A failed open consumed the cloned descriptor's shared OS cursor.
            // Restore the original reader before the existing push fallback.
            input.force_rewind()?;
            Ok(None)
        }
        Err(error) => Err(map_aac(error)),
    }
}

impl Pull {
    pub(super) fn recv(&mut self) -> Result<Option<AacBlock>> {
        if self.finished {
            return Ok(None);
        }
        let mut block: Option<AacBlock> = None;
        let mut yielded = false;
        let result = self.source.decode(|frame| {
            if AacBlock::append(&mut block, frame, self.channel)? {
                yielded = true;
                return Err(AacError::decode("AAC logical batch boundary"));
            }
            Ok(())
        });
        match result {
            Err(_) if yielded => Ok(block),
            Err(error) => {
                self.finished = true;
                Err(map_aac(error))
            }
            Ok(_) => {
                self.finished = true;
                Ok(block)
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, reason = "Test data")]
mod tests;
