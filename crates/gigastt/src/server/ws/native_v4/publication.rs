//! Cumulative transcript and the exact delta for each published packet.
use super::{TranscriptStyle, V4StreamingPacket, wire};
use crate::server::json_text;
use gigastt_core::transcript::WordInfo;

pub(super) struct Snapshot {
    style: TranscriptStyle,
    text: String,
    words: Vec<WordInfo>,
    next: usize,
}
impl Snapshot {
    pub(super) fn new(style: TranscriptStyle) -> Self {
        Self {
            style,
            text: String::new(),
            words: Vec::new(),
            next: 0,
        }
    }
    pub(super) fn started(&self) -> bool {
        self.next != 0
    }
    pub(super) fn publication(
        &mut self,
        packet: V4StreamingPacket,
        is_final: bool,
        evidence_confidence: Option<f32>,
    ) -> anyhow::Result<Option<String>> {
        let Some(delta) = self.apply(packet, is_final)? else {
            return Ok(None);
        };
        let message = if let Some(confidence) = evidence_confidence {
            wire::Transcript::with_evidence_confidence(
                &self.text,
                &self.words,
                &delta,
                is_final,
                Some(confidence),
            )
        } else {
            wire::Transcript::new(&self.text, &self.words, &delta, is_final)
        };
        Ok(Some(json_text(&message)))
    }
    fn apply(
        &mut self,
        packet: V4StreamingPacket,
        is_final: bool,
    ) -> anyhow::Result<Option<wire::Delta>> {
        anyhow::ensure!(packet.finished == is_final, "native v4 EOF mismatch");
        let delta = match (self.style, packet.raw, packet.e2e) {
            (TranscriptStyle::Raw, Some(d), None) | (TranscriptStyle::E2e, None, Some(d)) => d,
            _ => anyhow::bail!("native v4 style mismatch"),
        };
        self.next += 1;
        self.text.push_str(&delta.text);
        self.words.extend_from_slice(&delta.words);
        if !is_final && delta.text.is_empty() && delta.words.is_empty() && delta.tokens.is_empty() {
            return Ok(None);
        }
        Ok(Some(wire::Delta {
            packet_one_based: self.next,
            samples: packet.samples,
            encoded_frames: packet.encoded_frames,
            text: delta.text,
            words: delta.words,
            tokens: delta
                .tokens
                .into_iter()
                .map(|t| wire::Token {
                    id: t.id,
                    frame: t.frame,
                    confidence: t.confidence,
                })
                .collect(),
        }))
    }
}
