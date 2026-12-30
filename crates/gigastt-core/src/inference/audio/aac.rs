//! Bounded AAC ingest. syom handles AAC transports and raw Matroska access units;
//! Symphonia retains generic container demux and non-AAC MP4 tracks. The callback codec feeds windowed consumers
//! in bounded batches, while channel processing stays synchronous and incremental.

use std::sync::mpsc::{self, Receiver, SyncSender};
use std::thread::{self, JoinHandle};

use anyhow::{Context, Result};
use bytes::Bytes;
use syom::{AacError, DecodeOptions};

use super::input::Abort;
use super::pcm_source::ChannelSelect;
use super::resample::{ResampleTo16k, SampleRate};
use super::{MAX_SAMPLE_RATE, resolve_budget};
use crate::error::GigasttError;

mod adts_pull;
mod block;
mod buffered;
mod channels;
mod input;
mod matroska;
mod probe;
mod pull;
#[cfg(test)]
use block::append_plane;
use block::{AacBlock, append_mono_planes};
pub(super) use channels::{try_decode_planes_bytes, try_decode_planes_path, try_scan_bytes};
use input::{Reader, decode_reader_with_mode};
use probe::Transport;
pub(super) use probe::{ProbeHit, probe_bytes, probe_file, sniff_file};

// Logical cuts never change: the resampler observes each block individually.
const BATCH_FRAMES: usize = 24 * 1024;
type WorkerPacket = (AacBlock, Option<AacBlock>);
const WORKER_MESSAGE_CAPACITY: usize = 1;

/// Own the worker even during initialization and error exits.
struct Worker {
    rx: Option<Receiver<Result<WorkerPacket>>>,
    join: Option<JoinHandle<()>>,
    pending: Option<AacBlock>,
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.rx.take(); // Unblock a producer waiting to send before joining it.
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

impl Worker {
    fn recv(&mut self) -> Result<Option<AacBlock>> {
        if let Some(block) = self.pending.take() {
            return Ok(Some(block));
        }
        let Some(rx) = &self.rx else { return Ok(None) };
        match rx.recv() {
            Ok(Ok((first, second))) => {
                self.pending = second;
                Ok(Some(first))
            }
            Ok(Err(error)) => Err(error),
            Err(_) => {
                self.rx.take();
                if let Some(join) = self.join.take() {
                    anyhow::ensure!(join.join().is_ok(), "AAC decode thread panicked");
                }
                Ok(None)
            }
        }
    }
}

// One queued packet holds at most two blocks. The producer holds at most two
// more (including a blocked send), and the receiver one pending second block.
// Including the actively consumed block, the bound is six logical blocks,
// versus four before packing: two extra blocks, still independent of duration.
struct BlockSender {
    tx: SyncSender<Result<WorkerPacket>>,
    held: Option<AacBlock>,
    first: bool,
}
impl BlockSender {
    fn new(tx: SyncSender<Result<WorkerPacket>>) -> Self {
        Self {
            tx,
            held: None,
            first: true,
        }
    }

    fn send(&mut self, block: AacBlock) -> syom::Result<()> {
        if self.first {
            self.first = false;
            self.transmit((block, None))
        } else if let Some(first) = self.held.take() {
            self.transmit((first, Some(block)))
        } else {
            self.held = Some(block);
            Ok(())
        }
    }
    fn transmit(&self, packet: WorkerPacket) -> syom::Result<()> {
        self.tx
            .send(Ok(packet))
            .map_err(|_| AacError::decode("AAC consumer closed"))
    }
    fn flush(&mut self) -> syom::Result<()> {
        if let Some(block) = self.held.take() {
            self.transmit((block, None))?;
        }
        Ok(())
    }
    fn finish(mut self, result: syom::Result<()>, tail: Option<AacBlock>) {
        match result {
            Ok(()) => {
                if let Some(block) = tail
                    && self.send(block).is_err()
                {
                    return;
                }
                let _ = self.flush();
            }
            Err(error) => {
                // Completed logical blocks precede errors; incomplete PCM is discarded.
                if self.flush().is_ok() {
                    let _ = self.tx.send(Err(map_aac(error)));
                }
            }
        }
    }
}

pub(super) struct AacSource {
    producer: Producer,
    pending: Option<AacBlock>,
    pub(super) source_frames: usize,
    pub(super) sample_rate: u32,
    pub(super) max_samples: usize,
    pub(super) limit_secs: f64,
    pub(super) resampler: Box<ResampleTo16k>,
}

impl AacSource {
    pub(super) fn recv_block(&mut self, abort: Abort<'_>) -> Result<Option<AacBlock>> {
        match self.pending.take() {
            Some(block) => Ok(Some(block)),
            None => self.producer.recv(abort),
        }
    }
}

pub(super) fn try_open_bytes(
    data: Bytes,
    channel: ChannelSelect,
    max_audio_secs: Option<f64>,
) -> Result<Option<AacSource>> {
    let Some((transport, input)) = Reader::classify_bytes(data) else {
        return Ok(None);
    };
    open_input(input, transport, channel, max_audio_secs)
}

pub(super) fn try_open_path(
    path: &str,
    channel: ChannelSelect,
    max_audio_secs: Option<f64>,
) -> Result<Option<AacSource>> {
    let Some((transport, input)) = Reader::classify_path(path)? else {
        return Ok(None);
    };
    open_input(input, transport, channel, max_audio_secs)
}

fn open_input(
    mut input: Reader,
    transport: Transport,
    channel: ChannelSelect,
    max_audio_secs: Option<f64>,
) -> Result<Option<AacSource>> {
    match transport {
        Transport::Matroska => return open_matroska(input, channel, max_audio_secs),
        Transport::BareAdts => {
            let source = adts_pull::AdtsPull::new(input, channel, max_audio_secs);
            return finish_open(Producer::Adts(Box::new(source)), max_audio_secs);
        }
        Transport::SeekableM4a => match pull::try_open(&mut input, channel, max_audio_secs) {
            Ok(Some(source)) => {
                return finish_open(Producer::Pull(Box::new(source)), max_audio_secs);
            }
            Ok(None) => {} // Unsupported seek mode falls back to the push decoder.
            Err(error) if is_not_aac(&error) => return Ok(None),
            Err(error) => return Err(error),
        },
        Transport::Streaming => {}
    }
    let worker = spawn_worker_with_mode(input, channel, max_audio_secs, true)?;
    finish_open(Producer::Worker(worker), max_audio_secs)
}

fn open_matroska(
    input: Reader,
    channel: ChannelSelect,
    limit: Option<f64>,
) -> Result<Option<AacSource>> {
    let Some(source) = matroska::MatroskaSource::open(input, limit)? else {
        return Ok(None);
    };
    finish_open(Producer::Matroska(Box::new(source), channel), limit)
}

fn is_not_aac(error: &anyhow::Error) -> bool {
    matches!(error.downcast_ref::<AacError>(), Some(AacError::NotAac))
}

fn finish_open(mut producer: Producer, max_audio_secs: Option<f64>) -> Result<Option<AacSource>> {
    let first = match producer.recv(None) {
        Ok(Some(block)) => block,
        Ok(None) => anyhow::bail!("No audio track found"),
        Err(error) if is_not_aac(&error) => return Ok(None),
        Err(error) => return Err(error),
    };
    anyhow::ensure!(
        first.rate > 0 && first.rate <= MAX_SAMPLE_RATE,
        "Unsupported sample rate: {}Hz",
        first.rate
    );
    let (max_samples, limit_secs) = resolve_budget(max_audio_secs, first.rate);
    tracing::info!(
        "Audio (aac): {}Hz, {}ch (streaming windows)",
        first.rate,
        first.channels
    );
    Ok(Some(AacSource {
        sample_rate: first.rate,
        resampler: Box::new(ResampleTo16k::new(SampleRate(first.rate), None)),
        pending: Some(first),
        producer,
        source_frames: 0,
        max_samples,
        limit_secs,
    }))
}

// M4A is naturally seekable, so its documented callback pause contract permits
// a synchronous bounded pull. Transports requiring push retain their worker.
enum Producer {
    Worker(Worker),
    Pull(Box<pull::Pull>),
    Adts(Box<adts_pull::AdtsPull<Reader>>),
    Matroska(Box<matroska::MatroskaSource>, ChannelSelect),
}
impl Producer {
    fn recv(&mut self, abort: Abort<'_>) -> Result<Option<AacBlock>> {
        match self {
            Self::Worker(worker) => worker.recv(),
            Self::Pull(source) => source.recv(),
            Self::Adts(source) => source.recv(),
            Self::Matroska(source, channel) => source
                .next_block(abort)
                .map(|block| block.map(|b| b.into_selected(*channel))),
        }
    }
}

#[cfg(test)]
fn spawn_worker(
    input: Reader,
    channel: ChannelSelect,
    max_audio_secs: Option<f64>,
) -> Result<Worker> {
    spawn_worker_with_mode(input, channel, max_audio_secs, false)
}

fn spawn_worker_with_mode(
    mut input: Reader,
    channel: ChannelSelect,
    max_audio_secs: Option<f64>,
    known_push: bool,
) -> Result<Worker> {
    let (tx, rx) = mpsc::sync_channel(WORKER_MESSAGE_CAPACITY);
    let join = thread::Builder::new()
        .name("gigastt-aac".into())
        .spawn(move || {
            let mut sender = BlockSender::new(tx);
            let mut batch: Option<AacBlock> = None;
            let result = decode_reader_with_mode(
                &mut input,
                stream_options(max_audio_secs),
                known_push,
                |frame| {
                    if AacBlock::append(&mut batch, frame, channel)?
                        && let Some(block) = batch.take()
                    {
                        sender.send(block)?;
                    }
                    Ok(())
                },
            );
            sender.finish(result, batch);
        })
        .context("Failed to start AAC decode thread")?;
    Ok(Worker {
        rx: Some(rx),
        join: Some(join),
        pending: None,
    })
}

fn stream_options(max_audio_secs: Option<f64>) -> DecodeOptions {
    let mut opts = DecodeOptions::unbounded().with_max_sample_rate(MAX_SAMPLE_RATE);
    if let Some(secs) = max_audio_secs.filter(|secs| secs.is_finite() && *secs > 0.0) {
        opts = opts.with_max_duration_secs(secs);
    }
    opts
}

fn map_aac(error: AacError) -> anyhow::Error {
    match error {
        AacError::TooLong {
            observed_secs,
            max_secs,
        } => GigasttError::AudioTooLong {
            observed_secs,
            limit_secs: max_secs,
        }
        .into(),
        other => other.into(),
    }
}

#[cfg(test)]
#[path = "aac/tests/mono.rs"]
mod mono_plane_tests;
#[cfg(test)]
#[path = "aac/tests/support.rs"]
mod support;
#[cfg(test)]
#[path = "aac/tests/worker.rs"]
mod worker_packet_tests;
