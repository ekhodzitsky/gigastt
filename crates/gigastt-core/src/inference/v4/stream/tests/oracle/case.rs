//! Exercise one reference case, including packet errors and post-finish calls.
use super::*;

pub(super) struct CaseRun {
    case: Value,
    pcm: Vec<f32>,
    pub(super) out: PathBuf,
    pub(super) session: V4StreamingSession,
    next: usize,
    pass: bool,
    summaries: Vec<Value>,
}
impl CaseRun {
    pub(super) fn new(
        case: &Value,
        engine: &Arc<V4StreamingEngine>,
        styles: V4StreamingStyles,
        out: &Path,
    ) -> AnyResult<Self> {
        let id = string(&case["id"])?;
        ensure!(
            id.chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'),
            "invalid case id"
        );
        let pcm = case_pcm(case)?;
        let context = case_context(case)?;
        let session = match engine.profile {
            StreamProfile::V4 | StreamProfile::Ctc => engine.start_session(context, styles)?,
            StreamProfile::Multilingual => engine.start_internal(
                context,
                styles,
                // Retain the exact author's acoustic alignment oracle.
                Some((string(&case["language_hint"])?.parse()?, AuthorAlignment)),
            )?,
        };
        Self::with_session(case, pcm, session, out)
    }
    pub(super) fn with_session(
        case: &Value,
        pcm: Vec<f32>,
        session: V4StreamingSession,
        out: &Path,
    ) -> AnyResult<Self> {
        fs::create_dir(out)?;
        let pass = state_zero(&session);
        write_json(
            &out.join("reset.json"),
            &json!({"pass":pass,"state_sha256":fingerprint_state(session.state.as_ref().context("reset state")?)}),
        )?;
        Ok(Self {
            case: case.clone(),
            pcm,
            out: out.to_owned(),
            session,
            next: 0,
            pass,
            summaries: Vec::new(),
        })
    }
    pub(super) fn has_packet(&self) -> bool {
        self.case["packets"]
            .as_array()
            .is_some_and(|v| self.next < v.len())
    }
    pub(super) fn step(&mut self, counts: &mut Counts, physical: &PhysicalCounts) -> AnyResult<()> {
        let p = &self.case["packets"][self.next];
        ensure!(num(&p["row_index"])? == self.next + 1, "packet sequence");
        let metadata = read_json(&p["packet_metadata_path"], &p["packet_metadata_sha256"])?;
        let index = read_json(&p["arrays_index_path"], &p["arrays_index_sha256"])?;
        let row = &metadata["row"];
        let pcm = &self.pcm[num(&row["source_start_sample"])?..num(&row["source_end_sample"])?];
        ensure!(
            digest(&bytes(pcm)) == string(&row["pcm_sha256"])?,
            "packet SHA"
        );
        let key = format!("packet-{:04}", self.next + 1);
        let finished = row["final"].as_bool().context("final flag")?;
        let before = physical.snapshot();
        let cache_before = self.cache_before(row)?;
        let result = if row["kind"] == "flush" {
            self.session.flush(None)
        } else {
            self.session.push_pcm(pcm, finished, None)
        };
        let actual = physical.delta(before);
        let out = self.out.join(format!("{key}.f32le"));
        let evidence = PacketEvidence {
            pcm,
            metadata: &metadata,
            index,
            physical: actual,
            cache_before,
            out: &out,
        };
        let summary = result
            .map_err(anyhow::Error::from)
            .and_then(|packet| evaluate_packet(&self.session, &packet, counts, evidence));
        self.record(&key, summary, (row, actual))
    }
    fn cache_before(&self, row: &Value) -> AnyResult<Option<String>> {
        if num(&row["valid_encoded_frames"])? != 0 {
            return Ok(None);
        }
        let state = self.session.state.as_ref().context("cache before packet")?;
        Ok(Some(fingerprint_caches(state)))
    }
    fn record(
        &mut self,
        key: &str,
        result: AnyResult<Value>,
        failure: (&Value, [usize; 7]),
    ) -> AnyResult<()> {
        let summary = match result {
            Ok(summary) => summary,
            Err(error) => {
                let (row, actual) = failure;
                write_json(
                    &self.out.join(format!("{key}-technical-error.json")),
                    &json!({"error":format!("{error:#}"),"row":row,"actual_calls":actual,"terminal_failed":self.session.state.is_none()}),
                )?;
                return Err(error);
            }
        };
        self.pass &= summary["pass"] == true;
        write_json(&self.out.join(format!("{key}.json")), &summary)?;
        self.summaries.push(json!({"pass":summary["pass"],"packet":key,"signature":digest(&serde_json::to_vec(&summary)?)}));
        self.next += 1;
        Ok(())
    }
    fn check_finished(
        &mut self,
        counts: &mut Counts,
        physical: &PhysicalCounts,
    ) -> AnyResult<String> {
        let before = fingerprint_state(self.session.state.as_ref().context("finished state")?);
        for i in 1..=2 {
            let reference = &self.case["finished_noops"][i - 1];
            let reference = read_json(&reference["path"], &reference["sha256"])?;
            let noopspec = &reference["row"];
            let before_calls = physical.snapshot();
            let packet = after_finish(
                &mut self.session,
                &self.pcm,
                (i != 1).then_some(noopspec),
                "finished noop PCM identity",
            )?;
            let actual_calls = physical.delta(before_calls);
            let after =
                fingerprint_state(self.session.state.as_ref().context("post-finished state")?);
            let pass = reference_noop_pass(self.session.engine.profile, &reference)
                && actual_calls == [0; 7]
                && before == after
                && noop_response_valid(&packet, self.pcm.len());
            self.pass &= pass;
            counts.api += 1;
            counts.noop += 1;
            counts.bound()?;
            write_json(
                &self.out.join(format!("finished-noop-{i}.json")),
                &json!({"pass":pass,"before":before,"after":after,"actual_calls":actual_calls}),
            )?;
        }
        Ok(before)
    }
    pub(super) fn finish(
        &mut self,
        counts: &mut Counts,
        physical: &PhysicalCounts,
    ) -> AnyResult<Value> {
        let before = self.check_finished(counts, physical)?;
        let state = self.session.state.as_ref().context("final state")?;
        let prev = read_json(&self.case["result"]["path"], &self.case["result"]["sha256"])?;
        for (name, head) in [("raw", &state.raw), ("e2e", &state.e2e)] {
            if let Some(head) = head {
                for lane in ["pt", "ort"] {
                    let accumulated = if self.session.engine.head() == PackHead::Ctc {
                        &prev["results"]
                    } else {
                        &prev["accumulated"]
                    };
                    self.pass &= accumulated[lane][name]["text"] == head.published
                        && close_list(
                            &confidence(&head.tokens),
                            &accumulated[lane][name]["token_confidence"],
                            0.001,
                        );
                }
            }
        }
        let summary = json!({"pass":self.pass,"case":self.case["id"],"packets":self.summaries,"final_fingerprint":before,"final_samples":state.samples,"final_position":state.acoustic.position,"raw_text":state.raw.as_ref().map(|h|h.published.as_str()),"e2e_text":state.e2e.as_ref().map(|h|h.published.as_str())});
        write_json(&self.out.join("result.json"), &summary)?;
        Ok(summary)
    }
}
pub(super) fn case_context(case: &Value) -> AnyResult<V4StreamContext> {
    V4StreamContext::from_millis(u16::try_from(num(&case["future_context_ms"])?)?)
}
pub(super) fn case_pcm(case: &Value) -> AnyResult<Vec<f32>> {
    let data = fs::read(string(&case["pcm_path"])?)?;
    ensure!(digest(&data) == string(&case["pcm_sha256"])?, "PCM hash");
    let pcm = float_values(&data)?;
    ensure!(pcm.len() == num(&case["samples"])?, "PCM length");
    Ok(pcm)
}
pub(super) fn case_output_name(case: &Value) -> AnyResult<&str> {
    let id = string(&case["id"])?;
    ensure!(
        !id.is_empty()
            && id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'),
        "invalid case id"
    );
    Ok(id)
}
