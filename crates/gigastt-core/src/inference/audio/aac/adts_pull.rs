//! Bounded ADTS pull. Framing only partitions bytes; the codec validates them.
use std::io::{ErrorKind, Read};

use anyhow::Result;
use syom::{AacError, Decoder, Frame};

use super::super::pcm_source::ChannelSelect;
use super::{AacBlock, BATCH_FRAMES, map_aac, stream_options};

const READ_BYTES: usize = 4096;
const LOOKAHEAD: usize = 5;
const STASH_BYTES: usize = READ_BYTES + LOOKAHEAD;
// An ADTS AU holds at most four 1024-sample raw blocks with 2x SBR.
const MAX_NATIVE_SAMPLES_PER_AU: usize = 4 * 1024 * 2;

pub(super) struct AdtsPull<R> {
    reader: R,
    decoder: Decoder,
    channel: ChannelSelect,
    stash: Vec<u8>,
    scratch: Vec<u8>,
    scan: usize,
    fed: usize,
    remaining: usize,
    input_eof: bool,
    finished: bool,
    batch: Option<AacBlock>,
    ready: Option<AacBlock>,
    error: Option<anyhow::Error>,
    #[cfg(test)]
    forwarded: Option<Vec<u8>>,
    #[cfg(test)]
    feed_calls: usize,
}

impl<R: Read> AdtsPull<R> {
    pub(super) fn new(reader: R, channel: ChannelSelect, max_audio_secs: Option<f64>) -> Self {
        Self {
            reader,
            decoder: Decoder::new(stream_options(max_audio_secs)),
            channel,
            stash: Vec::with_capacity(STASH_BYTES),
            scratch: vec![0; READ_BYTES],
            scan: 0,
            fed: 0,
            remaining: 0,
            input_eof: false,
            finished: false,
            batch: None,
            ready: None,
            error: None,
            #[cfg(test)]
            forwarded: None,
            #[cfg(test)]
            feed_calls: 0,
        }
    }

    pub(super) fn recv(&mut self) -> Result<Option<AacBlock>> {
        loop {
            if let Some(block) = self.ready.take() {
                return Ok(Some(block));
            }
            if let Some(error) = self.error.take() {
                return Err(error);
            }
            if self.finished {
                return Ok(self.batch.take());
            }
            if let Err(error) = self.decode_next() {
                self.finished = true;
                self.batch = None; // Completed blocks still precede the error.
                self.error = Some(error);
            }
        }
    }

    fn decode_next(&mut self) -> Result<()> {
        let piece = self.next_piece()?;
        let emit = |frame: Frame<'_>| accept(&mut self.batch, &mut self.ready, self.channel, frame);
        if let Some((start, end)) = piece {
            self.fed = end;
            let bytes = &self.stash[start..end];
            #[cfg(test)]
            {
                self.feed_calls += 1;
                if let Some(forwarded) = &mut self.forwarded {
                    forwarded.extend_from_slice(bytes);
                }
            }
            self.decoder.feed(bytes, emit).map_err(map_aac)?;
        } else {
            self.finished = true;
            self.decoder.finish(emit).map_err(map_aac)?;
        }
        Ok(())
    }

    /// All bytes are forwarded exactly once. Already-fed lookahead can frame
    /// a header crossing a read without withholding errors from the codec.
    fn next_piece(&mut self) -> Result<Option<(usize, usize)>> {
        loop {
            let len = self.stash.len();
            if self.remaining > 0 {
                let count = self.remaining.min(len - self.fed);
                if count > 0 {
                    self.remaining -= count;
                    self.scan = self.fed + count;
                    return Ok(Some((self.fed, self.scan)));
                }
                if self.input_eof {
                    return Ok(None);
                }
                self.scan = len;
                self.refill()?;
                continue;
            }
            if self.input_eof && self.fed == len {
                return Ok(None);
            }
            if let Some((at, size)) = (self.scan..len.saturating_sub(LOOKAHEAD))
                .find_map(|at| unit_size(&self.stash[at..]).map(|size| (at, size)))
            {
                return self.frame_piece(at, size).map(Some);
            }
            // Do not cross back into a previously framed AU when retaining
            // the last five unframed bytes. They have already reached feed().
            self.scan = self.scan.max(len.saturating_sub(LOOKAHEAD));
            if self.fed < len {
                return Ok(Some((self.fed, len)));
            }
            if self.input_eof {
                return Ok(None);
            }
            self.refill()?;
        }
    }

    fn frame_piece(&mut self, at: usize, size: usize) -> Result<(usize, usize)> {
        if at > self.fed {
            self.scan = at;
            return Ok((self.fed, at));
        }
        let mut end = at + size;
        if at == self.fed && end <= self.stash.len() {
            end = self.group_end(end);
        }
        let available = end.min(self.stash.len());
        anyhow::ensure!(available > self.fed, "ADTS framing made no progress");
        self.remaining = end - available;
        self.scan = available;
        Ok((self.fed, available))
    }

    /// Group up to three complete AUs already buffered. Even at maximum
    /// expansion only the final AU may complete a batch, so no read or feed
    /// crosses the first ready block.
    fn group_end(&self, mut end: usize) -> usize {
        let partial = self.batch.as_ref().map_or(0, |block| block.frames);
        for units in 1..3 {
            if partial + units * MAX_NATIVE_SAMPLES_PER_AU >= BATCH_FRAMES {
                break;
            }
            let rest = &self.stash[end..];
            let Some(next) = unit_size(rest).filter(|&size| size <= rest.len()) else {
                break;
            };
            end += next;
        }
        end
    }

    fn refill(&mut self) -> Result<()> {
        anyhow::ensure!(
            self.fed == self.stash.len(),
            "ADTS read would withhold unfed bytes"
        );
        anyhow::ensure!(
            self.stash.len() - self.scan <= LOOKAHEAD,
            "ADTS compressed lookahead exceeded"
        );
        self.stash.drain(..self.scan);
        self.fed -= self.scan;
        self.scan = 0;
        let count = loop {
            match self.reader.read(&mut self.scratch) {
                Err(error) if error.kind() == ErrorKind::Interrupted => continue,
                other => break other.map_err(AacError::from).map_err(map_aac)?,
            }
        };
        self.input_eof = count == 0;
        anyhow::ensure!(
            self.stash.len() + count <= STASH_BYTES,
            "ADTS compressed stash exceeded"
        );
        self.stash.extend_from_slice(&self.scratch[..count]);
        Ok(())
    }
}

// syom recognizes the header and validates the stream. We only need the
// 13-bit frame length to stop feeding at a logical batch boundary.
fn unit_size(header: &[u8]) -> Option<usize> {
    syom::sniff_is_adts(header).then(|| {
        (usize::from(header[3] & 3) << 11)
            | (usize::from(header[4]) << 3)
            | (usize::from(header[5]) >> 5)
    })
}

fn accept(
    batch: &mut Option<AacBlock>,
    ready: &mut Option<AacBlock>,
    channel: ChannelSelect,
    frame: Frame<'_>,
) -> syom::Result<()> {
    if AacBlock::append(batch, frame, channel)? {
        if ready.is_some() {
            return Err(AacError::decode("ADTS feed exceeded one ready block"));
        }
        *ready = batch.take();
    }
    Ok(())
}

#[cfg(test)]
mod tests;
