//! Bounded file buffering that preserves cached bytes across absolute AU seeks.

use std::io::{self, BufReader, Read, Seek, SeekFrom};

const CAPACITY: usize = 64 * 1024;

pub(super) struct SmartBuffered<R> {
    inner: BufReader<R>,
    // Unknown initially and after any I/O error. Never base a relative seek on
    // a position that an unsuccessful BufReader operation may have invalidated.
    position: Option<u64>,
}

impl<R: Read + Seek> SmartBuffered<R> {
    pub(super) fn new(inner: R) -> Self {
        Self {
            inner: BufReader::with_capacity(CAPACITY, inner),
            position: None,
        }
    }

    pub(super) fn get_ref(&self) -> &R {
        self.inner.get_ref()
    }

    /// Drop cached bytes and reset the underlying reader absolutely. File
    /// clones share a physical offset: a clone or fallback must not reuse a
    /// stale cached position after another handle has moved that offset.
    pub(super) fn force_rewind(&mut self) -> io::Result<()> {
        let result = self.inner.seek(SeekFrom::Start(0));
        self.position = result.as_ref().ok().copied();
        result.map(|_| ())
    }
}

impl<R: Read + Seek> Read for SmartBuffered<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self.inner.read(buf) {
            Ok(count) => {
                self.position = self
                    .position
                    .and_then(|position| position.checked_add(count as u64));
                Ok(count)
            }
            Err(error) => {
                self.position = None;
                Err(error)
            }
        }
    }
}

impl<R: Read + Seek> Seek for SmartBuffered<R> {
    fn seek(&mut self, request: SeekFrom) -> io::Result<u64> {
        let result = match (request, self.position) {
            (SeekFrom::Start(target), Some(position)) => {
                let distance = i128::from(target) - i128::from(position);
                match i64::try_from(distance) {
                    Ok(distance) => self.inner.seek_relative(distance).map(|()| target),
                    Err(_) => self.inner.seek(request),
                }
            }
            _ => self.inner.seek(request),
        };
        self.position = result.as_ref().ok().copied();
        result
    }

    fn stream_position(&mut self) -> io::Result<u64> {
        if let Some(position) = self.position {
            return Ok(position);
        }
        let result = self.inner.stream_position();
        self.position = result.as_ref().ok().copied();
        result
    }
}

#[cfg(test)]
mod tests;
