//! PCM framing, resampling and one in-flight decode per admitted session.
use super::*;
use crate::server::{metrics::MetricsRegistry, ws};
use anyhow::Context;
use gigastt_core::{error::GigasttError, inference::audio as pcm};

const MAX_EMPTY_FRAMES: usize = 1_000;

#[derive(Default)]
pub(super) struct AudioInput {
    pub(super) rate: Option<u32>,
    pub(super) started: bool,
    empty_frames: usize,
    carry: Option<u8>,
}

impl AudioInput {
    pub(super) fn decode(&mut self, data: &[u8], peer: SocketAddr) -> Result<Option<Vec<f32>>> {
        if data.is_empty() {
            self.empty_frames += 1;
            let within_limit = self.empty_frames <= MAX_EMPTY_FRAMES;
            anyhow::ensure!(within_limit, "Empty frame limit exceeded");
            tracing::debug!(target: LOG_TARGET, %peer, count = self.empty_frames, "Skipping empty binary frame");
            return Ok(None);
        }
        // One byte closes Configure even when the first sample spans two frames.
        self.started = true;
        let samples = pcm::parse_pcm16_with_carry(data, &mut self.carry);
        if self.carry.is_some() {
            tracing::warn!(target: LOG_TARGET, %peer, bytes = data.len(), "Odd-length PCM stream, deferring 1 byte");
        }
        Ok(Some(samples))
    }

    fn resample(&self, samples: Vec<f32>, state: &mut StreamingState) -> Result<Vec<f32>> {
        let rate = self.rate.unwrap_or(ws::DEFAULT_SAMPLE_RATE);
        if rate == 16000 {
            return Ok(samples);
        }
        pcm::resample_with_cache(
            samples,
            pcm::SampleRate(rate),
            pcm::SampleRate(16000),
            &mut state.resampler,
            &mut state.resample_output_buf,
        )?;
        Ok(std::mem::take(&mut state.resample_output_buf))
    }
}

type ChunkResult = Result<Vec<TranscriptSegment>, GigasttError>;

impl Decoder {
    pub(super) fn process(
        mut self,
        engine: &Engine,
        samples: &[f32],
    ) -> (Self, std::thread::Result<ChunkResult>) {
        let result = self.catch(|d| engine.process_chunk(samples, &mut d.state, &mut d.slot));
        (self, result)
    }
}

impl Session<'_> {
    pub(in crate::server::ws) async fn binary(
        &mut self,
        sink: &mut WsSink,
        data: axum::body::Bytes,
        metrics: Option<&Arc<MetricsRegistry>>,
    ) -> Result<FrameOutcome> {
        let peer = self.peer;
        let samples = match self.input.decode(&data, peer) {
            Ok(Some(samples)) => samples,
            Ok(None) => return Ok(FrameOutcome::Continue),
            Err(error) => return reject_empty_frames(sink, peer, error).await,
        };
        let mut work = self.decoder.take().context("Streaming decoder lost")?;
        let samples = self.input.resample(samples, &mut work.state)?;
        let engine = self.engine.clone();
        let handle = spawn_worker(move || work.process(&engine, &samples));
        let (work, decoded) = match await_decode(handle, &self.control).await {
            Ok(Ok(output)) => output,
            Ok(Err(error)) => {
                tracing::error!(target: LOG_TARGET, "spawn_blocking join error for {peer}: {error}");
                anyhow::bail!("Blocking task join failed")
            }
            Err(reason) => {
                if let (StreamAbort::Timeout, Some(reg)) = (&reason, metrics) {
                    reg.counter_inc("gigastt_inference_timeouts_total", &[], 1);
                }
                return send_abort(sink, &self.control, reason).await;
            }
        };
        let Ok(result) = decoded else {
            return self.recover(sink, work).await;
        };
        self.decoder = Some(work);
        self.publish(sink, result).await
    }

    async fn publish(&mut self, sink: &mut WsSink, result: ChunkResult) -> Result<FrameOutcome> {
        let peer = self.peer;
        match result {
            Ok(segments) => {
                for seg in segments {
                    let msg = if seg.is_final {
                        ServerMessage::Final(seg)
                    } else {
                        ServerMessage::Partial(seg)
                    };
                    send_server_message(sink, &msg).await?;
                }
            }
            Err(GigasttError::Cancelled) => {
                return send_abort(sink, &self.control, StreamAbort::Cancelled).await;
            }
            Err(e) => {
                tracing::error!(target: LOG_TARGET, "Inference error for {peer}: {e:#}");
                let error = frame_error(
                    "inference_error",
                    "Inference failed. Please check audio format.",
                );
                send_server_message(sink, &error).await?;
            }
        }
        Ok(FrameOutcome::Continue)
    }
}

async fn reject_empty_frames(
    sink: &mut WsSink,
    peer: SocketAddr,
    error: anyhow::Error,
) -> Result<FrameOutcome> {
    tracing::warn!(target: LOG_TARGET, "Empty binary frame spam from {peer}, closing connection");
    ws::notify_terminal(sink, frame_error("policy_violation", error.to_string())).await;
    ws::close_socket(sink, 1008, "policy violation").await;
    Err(error)
}
