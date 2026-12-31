//! Per-packet checks against the frozen streaming replay.
use super::*;

pub(super) struct PacketEvidence<'a> {
    pub(super) out: &'a Path,
    pub(super) pcm: &'a [f32],
    pub(super) metadata: &'a Value,
    pub(super) index: Value,
    pub(super) physical: [usize; 7],
    pub(super) cache_before: Option<String>,
}

pub(super) fn evaluate_packet(
    session: &V4StreamingSession,
    packet: &V4StreamingPacket,
    counts: &mut Counts,
    evidence: PacketEvidence<'_>,
) -> AnyResult<Value> {
    let view = PacketView::new(session, packet)?;
    let metadata = evidence.metadata;
    let row = &metadata["row"];
    let trace = &packet.trace;
    let conditioned = view.profile == StreamProfile::Multilingual;
    let mut a = Archive::new(evidence.out, evidence.index, conditioned)?;
    if let Some(hint) = session.hint {
        check_hint(&mut a, hint, trace, metadata)?;
    }
    a.check("geometry", geometry(packet, view.state, row)?);
    let styles = session.styles;
    let selected = packet.raw.is_some() == styles.raw() && packet.e2e.is_some() == styles.e2e();
    a.check("head_selection", selected);
    let calls = expected_calls(session, &metadata["ort"]["calls"]);
    a.check("physical_call_counts", evidence.physical == calls);
    check_features(&mut a, trace, evidence.pcm, view.profile.channels())?;
    let cache_before = evidence.cache_before;
    let retained = cache_before.as_deref().map(|s| (s, trace.valid_encoded));
    let cache_after = check_cache(&mut a, view.state, metadata, retained)?;
    let raw = view.check(&mut a, metadata, TranscriptStyle::Raw)?;
    let e2e = view.check(&mut a, metadata, TranscriptStyle::E2e)?;
    a.raw.flush()?;
    counts.record(packet, a.offset);
    counts.bound()?;
    Ok(json!({
        "pass":a.pass,"arrays":a.arrays,"checks":a.checks,"raw":raw,"e2e":e2e,
        "samples":packet.samples,"encoded_frames":packet.encoded_frames,"cache_valid":view.state.acoustic.cache_valid,
        "physical_calls":evidence.physical,"cache_before":cache_before,"cache_after":cache_after,
        "finished":packet.finished,"trace_bytes":a.offset,"row":row
    }))
}

fn check_hint(
    a: &mut Archive,
    hint: LanguageHint,
    trace: &PacketTrace,
    metadata: &Value,
) -> AnyResult<()> {
    let vector = hint.as_vector();
    let hash = digest(&bytes(&vector));
    a.check(
        "conditioned_session_hint",
        metadata["ort"]["before"]["language"]["sha256"] == hash
            && metadata["ort"]["after"]["language"]["sha256"] == hash,
    );
    if trace.valid_encoded > 0 {
        a.check("conditioned_feed", trace.language_vector == vector);
        let input = &trace.language_vector;
        a.exact("actual_graph_language_vector", &[1, 32], input)?;
    } else {
        a.check("conditioned_no_admission", trace.language_vector.is_empty());
    }
    Ok(())
}

fn geometry(packet: &V4StreamingPacket, state: &State, row: &Value) -> AnyResult<bool> {
    let trace = &packet.trace;
    let cache = &state.acoustic;
    Ok(packet.samples == num(&row["utterance_samples_after"])?
        && packet.finished == row["final"].as_bool().context("final")?
        && packet.encoded_frames == num(&row["position_after"])?
        && cache.cache_valid == num(&row["export_cache_valid_after"])?
        && cache.wave.len() == num(&row["wave_buffer_after_samples"])?
        && cache.pending.len() == MELS * num(&row["mel_pending_after"])?
        && trace.new_mel.len() == MELS * num(&row["new_mel_frames"])?
        && trace.physical_mel == num(&row["ready_mel_physical"])?
        && trace.valid_mel == num(&row["ready_mel_valid"])?
        && trace.physical_encoded == num(&row["physical_encoded_frames"])?
        && trace.valid_encoded == num(&row["valid_encoded_frames"])?)
}

fn expected_calls(session: &V4StreamingSession, high: &Value) -> [usize; 7] {
    let [e, ej, r, rj] = if session.engine.head() == PackHead::Ctc {
        ["e2e_ctc_head", "", "raw_ctc_head", ""]
    } else {
        ["e2e_predict", "e2e_joint", "raw_predict", "raw_joint"]
    };
    ["preprocessor", "frontend", "step", e, ej, r, rj].map(|key| {
        if (key.starts_with("raw_") && !session.styles.raw())
            || (key.starts_with("e2e_") && !session.styles.e2e())
        {
            0
        } else {
            high[key].as_u64().unwrap_or(0) as usize
        }
    })
}

fn check_features(a: &mut Archive, t: &PacketTrace, pcm: &[f32], channels: usize) -> AnyResult<()> {
    a.exact("packet_waveform", &[pcm.len()], pcm)?;
    let input = &t.feature_input;
    if !input.is_empty() {
        a.exact("feature_input", &[1, input.len()], input)?;
    }
    a.mel("new_mel", &[1, MELS, t.new_mel.len() / MELS], &t.new_mel)?;
    a.mel("ready_mel", &[1, MELS, t.valid_mel], &t.ready_mel)?;
    if t.valid_encoded > 0 {
        a.mel("front_input", &[1, MELS, t.physical_mel], &t.padded_mel)?;
        let frames = t.physical_encoded;
        a.compare("pre_encoded", &[1, frames, channels], &t.pre_encoded)?;
        a.compare(
            "encoded_physical",
            &[1, channels, frames],
            &t.encoded_physical,
        )?;
    }
    let shape = [1, channels, t.valid_encoded];
    a.compare("encoded_valid", &shape, &t.encoded_valid)
}

fn check_cache(
    a: &mut Archive,
    state: &State,
    metadata: &Value,
    retained: Option<(&str, usize)>,
) -> AnyResult<Option<String>> {
    let cache = &state.acoustic;
    a.exact("wave_after", &[cache.wave.len()], &cache.wave)?;
    let pending = &cache.pending;
    a.mel("pending_after", &[1, MELS, pending.len() / MELS], pending)?;
    if let Some((before, valid_encoded)) = retained {
        // Official archives keep raw caches only for admitted rows.
        let after = fingerprint_caches(state);
        let reference_retained = ["pt", "ort"].into_iter().all(|lane| {
            ["front", "caches"]
                .into_iter()
                .all(|key| metadata[lane]["before"][key] == metadata[lane]["after"][key])
        });
        a.check(
            "no_ready_cache_unchanged",
            reference_retained && before == after && valid_encoded == 0,
        );
        return Ok(Some(after));
    }
    for (i, t) in cache.front.iter().enumerate() {
        a.tensor(&format!("front_state_{i}"), t, false)?;
    }
    for (i, t) in cache.layers.iter().enumerate() {
        a.tensor(&format!("cache_state_{i}"), t, true)?;
    }
    Ok(None)
}

struct PacketView<'a> {
    state: &'a State,
    packet: &'a V4StreamingPacket,
    profile: StreamProfile,
}

impl<'a> PacketView<'a> {
    fn new(session: &'a V4StreamingSession, packet: &'a V4StreamingPacket) -> AnyResult<Self> {
        let state = session
            .state
            .as_ref()
            .context("missing native state after successful packet")?;
        Ok(Self {
            state,
            packet,
            profile: session.engine.profile,
        })
    }

    fn check(
        &self,
        a: &mut Archive,
        metadata: &Value,
        style: TranscriptStyle,
    ) -> AnyResult<Option<Value>> {
        let (delta, state) = match style {
            TranscriptStyle::Raw => (&self.packet.raw, &self.state.raw),
            TranscriptStyle::E2e => (&self.packet.e2e, &self.state.e2e),
        };
        let (Some(delta), Some(state)) = (delta, state) else {
            return Ok(None);
        };
        HeadCheck {
            name: style.as_str(),
            state,
            delta,
            blank: self.profile.blank(style),
        }
        .evaluate(a, metadata)
        .map(Some)
    }
}
