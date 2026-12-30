//! Shared callback driver for windowed decode and synchronous channel scans.
use anyhow::Context;
use bytes::Bytes;
use std::io::{Cursor, Read, Seek, SeekFrom};
use syom::{AacError, DecodeOptions, Frame, M4aSeek, decode_read_streaming};

use super::buffered::SmartBuffered;
use super::probe::{self, Transport, has_m4a_prefix};

pub(super) enum Reader {
    File(std::fs::File),
    Buffered(SmartBuffered<std::fs::File>),
    Mem(Cursor<Bytes>),
}

impl Reader {
    pub(super) fn classify_bytes(data: Bytes) -> Option<(Transport, Self)> {
        let transport = probe::classify_slice(&data)?;
        Some((transport, Self::bytes(data)))
    }

    pub(super) fn classify_path(path: &str) -> anyhow::Result<Option<(Transport, Self)>> {
        let mut file = std::fs::File::open(path)
            .with_context(|| format!("Failed to open audio file: {path}"))?;
        Ok(probe::classify_file(&mut file)?.map(|transport| (transport, Self::File(file))))
    }

    pub(super) fn bytes(data: Bytes) -> Self {
        Self::Mem(Cursor::new(data))
    }

    pub(super) fn clone_for_pull(&self) -> std::io::Result<Self> {
        let mut copy = match self {
            Self::Mem(cursor) => Self::bytes(cursor.get_ref().clone()),
            Self::File(file) => Self::Buffered(SmartBuffered::new(file.try_clone()?)),
            Self::Buffered(file) => Self::Buffered(SmartBuffered::new(file.get_ref().try_clone()?)),
        };
        copy.force_rewind()?;
        Ok(copy)
    }

    // File::try_clone shares the OS cursor. Always issue an absolute rewind,
    // even when a buffer's cached logical position already claims to be zero.
    pub(super) fn force_rewind(&mut self) -> std::io::Result<()> {
        match self {
            Self::Buffered(file) => file.force_rewind(),
            other => other.seek(SeekFrom::Start(0)).map(|_| ()),
        }
    }
}

impl Read for Reader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::File(file) => file.read(buf),
            Self::Buffered(file) => file.read(buf),
            Self::Mem(cursor) => cursor.read(buf),
        }
    }
}

impl Seek for Reader {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        match self {
            Self::File(file) => file.seek(pos),
            Self::Buffered(file) => file.seek(pos),
            Self::Mem(cursor) => cursor.seek(pos),
        }
    }
}

/// The channel consumer may use an already-parsed seekable M4A presentation
/// length as a reservation hint. Push transports have no such hint.
pub(super) fn decode_reader<R: Read + Seek>(
    reader: &mut R,
    opts: DecodeOptions,
    emit: impl FnMut(Frame<'_>, Option<u64>) -> syom::Result<()>,
) -> syom::Result<()> {
    decode_reader_inner(reader, opts, false, emit)
}

pub(super) fn decode_reader_with_mode<R: Read + Seek>(
    reader: &mut R,
    opts: DecodeOptions,
    known_push: bool,
    mut emit: impl FnMut(Frame<'_>) -> syom::Result<()>,
) -> syom::Result<()> {
    decode_reader_inner(reader, opts, known_push, |frame, _| emit(frame))
}

fn decode_reader_inner<R: Read + Seek>(
    reader: &mut R,
    opts: DecodeOptions,
    known_push: bool,
    mut emit: impl FnMut(Frame<'_>, Option<u64>) -> syom::Result<()>,
) -> syom::Result<()> {
    if !known_push && has_m4a_prefix(reader)? {
        match M4aSeek::open(&mut *reader, opts.clone()) {
            Ok(mut seek) => {
                let presentation = seek.presentation_len();
                return seek
                    .decode(|frame| emit(frame, Some(presentation)))
                    .map(|_| ());
            }
            // Bounded fragmented MP4 uses the push decoder.
            Err(AacError::Unsupported(_)) => {
                reader.seek(SeekFrom::Start(0))?;
            }
            Err(error) => return Err(error),
        }
    }
    decode_read_streaming(reader, &opts, |frame| emit(frame, None)).map(|_| ())
}

#[cfg(test)]
#[path = "input/tests.rs"]
mod transport_tests;
