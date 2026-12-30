//! Reset and no-op checks for streaming sessions.
use super::*;

fn caches(s: &State) -> impl Iterator<Item = &Tensor> {
    s.acoustic.front.iter().chain(&s.acoustic.layers)
}

fn head_zero(head: &HeadState, blank: usize) -> bool {
    head.tokens.is_empty()
        && head.published.is_empty()
        && head.published_words == 0
        && match &head.decoder {
            StreamDecoder::Rnnt(g) => {
                g.label == blank
                    && g.frame_offset == 0
                    && g.h.iter().chain(&g.c).all(|v| v.to_bits() == 0)
                    && g.prediction.is_none()
            }
            StreamDecoder::Ctc(c) => c.previous.is_none() && c.frame_offset == 0,
        }
}

pub(super) fn state_zero(session: &V4StreamingSession) -> bool {
    let Some(s) = &session.state else {
        return false;
    };
    let reset = |h: &HeadState, style| head_zero(h, session.engine.profile.blank(style));
    s.samples == 0
        && !s.finished
        && s.acoustic.position == 0
        && s.acoustic.cache_valid == 0
        && s.acoustic.pending.is_empty()
        && s.acoustic.wave.is_empty()
        && caches(s).all(|t| {
            t.view()
                .data()
                .as_f32()
                .is_some_and(|d| d.iter().all(|v| v.to_bits() == 0))
        })
        && s.raw
            .as_ref()
            .is_none_or(|h| reset(h, TranscriptStyle::Raw))
        && s.e2e
            .as_ref()
            .is_none_or(|h| reset(h, TranscriptStyle::E2e))
}

pub(super) fn fingerprint_caches(state: &State) -> String {
    let mut hash = Sha256::new();
    for t in caches(state) {
        hash.update(t.shape().dims().len().to_le_bytes());
        for dim in t.shape().dims() {
            hash.update(dim.to_le_bytes());
        }
        hash.update(bytes(t.view().data().as_f32().unwrap_or_default()));
    }
    hex_digest(hash.finalize().as_slice())
}

fn hash_head(hash: &mut Sha256, h: &HeadState) {
    match &h.decoder {
        StreamDecoder::Rnnt(g) => {
            hash.update(g.label.to_le_bytes());
            hash.update(g.frame_offset.to_le_bytes());
            hash.update(bytes(&g.h));
            hash.update(bytes(&g.c));
            if let Some(p) = &g.prediction {
                for values in [&p.values, &p.h, &p.c] {
                    hash.update(bytes(values));
                }
            }
        }
        StreamDecoder::Ctc(c) => {
            hash.update(c.previous.unwrap_or(usize::MAX).to_le_bytes());
            hash.update(c.frame_offset.to_le_bytes());
        }
    }
    for t in &h.tokens {
        hash.update(t.id.to_le_bytes());
        hash.update(t.frame.to_le_bytes());
        hash.update(t.confidence.to_le_bytes());
    }
    hash.update(h.published.as_bytes());
    hash.update(h.published_words.to_le_bytes());
}

pub(super) fn fingerprint_state(state: &State) -> String {
    let mut hash = Sha256::new();
    hash.update(state.samples.to_le_bytes());
    hash.update(state.acoustic.position.to_le_bytes());
    hash.update(state.acoustic.cache_valid.to_le_bytes());
    hash.update(usize::from(state.finished).to_le_bytes());
    hash.update(bytes(&state.acoustic.wave));
    hash.update(bytes(&state.acoustic.pending));
    for t in caches(state) {
        hash.update(bytes(t.view().data().as_f32().unwrap_or_default()));
    }
    for h in state.raw.iter().chain(&state.e2e) {
        hash_head(&mut hash, h);
    }
    hex_digest(hash.finalize().as_slice())
}
// The independently qualified helper receipts have different explicit schema
// keys. Never accept the other profile's success flag as a fallback.
pub(super) fn reference_noop_pass(profile: StreamProfile, reference: &Value) -> bool {
    match profile {
        StreamProfile::V4 | StreamProfile::Ctc => reference["pass"] == true,
        StreamProfile::Multilingual => reference["pass_noop"] == true,
    }
}
pub(super) fn noop_response_valid(packet: &V4StreamingPacket, samples: usize) -> bool {
    packet.finished
        && packet.samples == samples
        && [&packet.raw, &packet.e2e].into_iter().flatten().all(|h| {
            h.text.is_empty()
                && h.words.is_empty()
                && h.tokens.is_empty()
                && h.trace.predictor_inputs.is_empty()
                && h.trace.joint_inputs.is_empty()
                && h.ctc_labels.is_empty()
                && h.ctc_log_probs.is_empty()
        })
        && packet.trace.new_mel.is_empty()
}

pub(super) fn after_finish(
    session: &mut V4StreamingSession,
    pcm: &[f32],
    row: Option<&Value>,
    mismatch: &'static str,
) -> AnyResult<V4StreamingPacket> {
    let Some(row) = row else {
        return Ok(session.flush(None)?);
    };
    let slice = &pcm[num(&row["source_start_sample"])?..num(&row["source_end_sample"])?];
    ensure!(
        digest(&bytes(slice)) == string(&row["pcm_sha256"])?,
        mismatch
    );
    Ok(session.push_pcm(slice, false, None)?)
}
