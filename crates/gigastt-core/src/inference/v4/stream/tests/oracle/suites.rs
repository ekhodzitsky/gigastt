//! Run each frozen schedule with its original reset, interleaving and call-count gates.
use super::*;
use std::env::var;

struct Suite {
    output: PathBuf,
    engine: Arc<V4StreamingEngine>,
    counts: Arc<PhysicalCounts>,
    actual: Counts,
    summaries: BTreeMap<String, Value>,
    pass: bool,
}

pub(super) fn manifest(name: &str) -> AnyResult<Value> {
    read_json(&json!(var(name)?), &json!(var(format!("{name}_SHA256"))?))
}

fn record_load<T>(
    loaded: Result<T, GigasttError>,
    output: &Path,
    counts: &PhysicalCounts,
) -> AnyResult<T> {
    match loaded {
        Ok(engine) => Ok(engine),
        Err(e) => {
            write_json(
                &output.join("load-error.json"),
                &json!({"error":format!("{e:?}"),"actual_calls":counts.snapshot()}),
            )?;
            Err(e.into())
        }
    }
}

impl Suite {
    fn load(profile: StreamProfile, pack: &Path, mkl: &Path, output: PathBuf) -> AnyResult<Self> {
        fs::create_dir(&output)?;
        let counts = Arc::new(PhysicalCounts::default());
        let engine = match profile {
            StreamProfile::Ctc => V4StreamingEngine::load_ctc(pack, mkl)?,
            StreamProfile::V4 => record_load(V4StreamingEngine::load(pack, mkl), &output, &counts)?,
            StreamProfile::Multilingual => {
                let loaded = MultilingualV2StreamingEngine::load(pack, mkl);
                let engine = record_load(loaded, &output, &counts)?;
                Arc::try_unwrap(engine.shared)
                    .map_err(|_| anyhow::anyhow!("native owner not unique before first state"))?
            }
        };
        Ok(Self {
            output,
            engine: Arc::new(instrument(engine, &counts)),
            counts,
            actual: Counts {
                conditioned: profile == StreamProfile::Multilingual,
                ..Counts::default()
            },
            summaries: BTreeMap::new(),
            pass: true,
        })
    }

    fn complete(&self, result: AnyResult<()>, message: &'static str) -> AnyResult<()> {
        let failure = result.as_ref().err().map(|e| format!("{e:#}"));
        write_json(
            &self.output.join("completion.json"),
            &json!({
                "pass": self.pass && result.is_ok(), "failure": failure,
                "pack_identity": self.engine.pack_identity(), "counts": self.actual.value(),
                "physical_counts": self.counts.snapshot(), "cases": self.summaries,
            }),
        )?;
        result?;
        ensure!(self.pass, message);
        Ok(())
    }

    fn save_counts(&self, name: &str) -> AnyResult<()> {
        write_json(
            &self.output.join(name),
            &json!({"counts": self.actual.value(),"physical": self.counts.snapshot(),"pass": self.pass}),
        )
    }

    // Physical calls are observed through delegating wrappers, never inferred from packet geometry.
    fn check_sessions(&mut self, calls: [usize; 7]) {
        let a = &self.actual;
        let predictors = calls[3] + calls[5];
        let joiners = calls[4] + calls[6];
        self.pass &= calls[..3] == [a.feature, a.front, a.front]
            && predictors == a.predict
            && joiners == a.joint;
    }

    fn record(&mut self, id: &str, summary: Value) {
        self.pass &= summary["pass"] == true;
        self.summaries.insert(id.to_owned(), summary);
    }

    fn play(&mut self, run: &mut CaseRun) -> AnyResult<Value> {
        while run.has_packet() {
            run.step(&mut self.actual, &self.counts)?;
        }
        run.finish(&mut self.actual, &self.counts)
    }

    fn check_reset(&self, summary: &mut Value, previous: &str, out: &Path) -> AnyResult<()> {
        let reason = match self.engine.profile {
            StreamProfile::Ctc => "missing exact reset reference",
            _ => "missing reset replay reference",
        };
        let expected = self.summaries.get(previous).context(reason)?;
        let exact = same_replay(summary, expected);
        summary["same_context_reset_bit_exact"] = json!(exact);
        summary["pass"] = json!(summary["pass"] == true && exact);
        write_json(&out.join("result.json"), summary)
    }

    fn replay(&mut self, cases: &[Value]) -> AnyResult<()> {
        let mut prior = None::<V4StreamingSession>;
        let ctc = self.engine.profile == StreamProfile::Ctc;
        for case in cases {
            let id = case_output_name(case)?;
            if ctc && self.summaries.contains_key(id) {
                continue;
            }
            let path = self.output.join(id);
            let mut run = if let Some(mut session) = prior.take() {
                session.reset(case_context(case)?)?;
                CaseRun::with_session(case, case_pcm(case)?, session, &path)?
            } else {
                CaseRun::new(case, &self.engine, V4StreamingStyles::Both, &path)?
            };
            let mut summary = self.play(&mut run)?;
            if let Some(previous) = case["same_context_exact_reset_replay_of"].as_str() {
                self.check_reset(&mut summary, previous, &run.out)?;
            }
            self.record(id, summary);
            prior = Some(run.session);
        }
        if !ctc {
            let a = &self.actual;
            self.pass &= exact_counts(a, [1109, 38, 514, 3930, 1028])
                && a.feature == 1037
                && a.physical == 4028
                && a.predict == 1241
                && a.joint == 2395;
            self.save_counts("standard-counts.json")?;
        }
        drop(prior);
        Ok(())
    }

    fn third_rejected(&self) -> bool {
        let context = V4StreamContext::Ms320;
        let styles = V4StreamingStyles::Both;
        if self.engine.profile != StreamProfile::Multilingual {
            return self.engine.start_session(context, styles).is_err();
        }
        let before = self.counts.snapshot();
        let hint = Some((LanguageHint::default(), AuthorAlignment));
        self.engine.start_internal(context, styles, hint).is_err()
            && self.counts.delta(before) == [0; 7]
    }

    fn interleave(&mut self, left: (&str, CaseRun), right: (&str, CaseRun)) -> AnyResult<()> {
        let (name_a, mut a) = left;
        let (name_b, mut b) = right;
        let limit = self.third_rejected();
        while a.has_packet() || b.has_packet() {
            if a.has_packet() {
                a.step(&mut self.actual, &self.counts)?;
            }
            if b.has_packet() {
                b.step(&mut self.actual, &self.counts)?;
            }
        }
        for (name, run) in [(name_a, &mut a), (name_b, &mut b)] {
            let summary = run.finish(&mut self.actual, &self.counts)?;
            self.record(name, summary);
        }
        drop(a);
        drop(b);
        let released = self.engine.active.load(Ordering::Acquire) == 0
            && self.engine.request.try_lock().is_some();
        self.pass &= limit && released;
        let mut receipt = json!({"third_state_rejected":limit,"both_released":released});
        let path = if self.engine.profile == StreamProfile::Ctc {
            "interleave-ownership.json"
        } else {
            receipt["pass"] = json!(limit && released);
            "slot-release.json"
        };
        write_json(&self.output.join(path), &receipt)
    }

    fn run(&self, case: &Value, styles: V4StreamingStyles, id: &str) -> AnyResult<CaseRun> {
        CaseRun::new(case, &self.engine, styles, &self.output.join(id))
    }

    fn bilingual(&mut self, cases: &[Value], alt: &Value) -> AnyResult<()> {
        self.replay(cases)?;
        let id = case_output_name(alt)?;
        let mut run = self.run(alt, V4StreamingStyles::Both, id)?;
        let summary = self.play(&mut run)?;
        self.record(id, summary);
        drop(run);
        self.pass &= exact_counts(&self.actual, [1118, 40, 521, 4044, 1042]);
        self.save_counts("alternate-counts.json")?;
        let raw = find(cases, "ctx160-ru_short", "missing interleave raw")?;
        let e2e = find(cases, "ctx640-en_short", "missing interleave e2e")?;
        let left = "interleave-ctx160-ru_short-raw";
        let right = "interleave-ctx640-en_short-e2e";
        let a = self.run(raw, V4StreamingStyles::Raw, left)?;
        let b = self.run(e2e, V4StreamingStyles::E2e, right)?;
        self.interleave((left, a), (right, b))?;
        self.pass &= exact_counts(&self.actual, [1187, 44, 557, 4266, 1078])
            && self.actual.feature == 1105
            && self.actual.physical == 4376
            && self.counts.snapshot() == [1105, 557, 557, 706, 1302, 614, 1231];
        self.check_sessions(self.counts.snapshot());
        Ok(())
    }

    fn reset_language(
        &mut self,
        inner: V4StreamingSession,
        case: &Value,
        reset: &Value,
    ) -> AnyResult<()> {
        let id = case_output_name(reset)?;
        let mut session = MultilingualV2StreamingSession {
            hint: string(&case["language_hint"])?.parse()?,
            inner,
        };
        let before = self.counts.snapshot();
        session.set_language(string(&reset["language_hint"])?.parse()?)?;
        ensure!(
            self.counts.delta(before) == [0; 7] && state_zero(&session.inner),
            "conditioned language reset must clear all state without inference"
        );
        let path = self.output.join(id);
        let mut run = CaseRun::with_session(reset, case_pcm(reset)?, session.inner, &path)?;
        let summary = self.play(&mut run)?;
        self.record(id, summary);
        Ok(())
    }

    fn conditioned(&mut self, cases: &[Value]) -> AnyResult<()> {
        // Reset the second owner immediately after its final packet. Release it before the pair.
        for (index, case) in cases[..7].iter().enumerate() {
            let id = case_output_name(case)?;
            let mut run = self.run(case, V4StreamingStyles::Both, id)?;
            let summary = self.play(&mut run)?;
            self.record(id, summary);
            if index == 1 {
                self.reset_language(run.session, case, &cases[9])?;
            }
        }
        let left = case_output_name(&cases[7])?;
        let a = self.run(&cases[7], V4StreamingStyles::Both, left)?;
        let right = case_output_name(&cases[8])?;
        let b = self.run(&cases[8], V4StreamingStyles::Both, right)?;
        self.interleave((left, a), (right, b))?;
        let identical = same_replay(
            &self.summaries["en_ru_interleaved_320"],
            &self.summaries["en_ru_reset_320"],
        );
        self.pass &= identical;
        write_json(
            &self.output.join("conditioned-reset-replay.json"),
            &json!({"pass":identical,"comparison":"fresh simultaneous ru versus completed en reset to ru","actual_schedule":"reset immediately after en before other pair"}),
        )?;
        let physical = self.counts.snapshot();
        let a = &self.actual;
        self.pass &= exact_counts(a, [421, 20, 187, 1518, 374])
            && a.feature == 388
            && a.physical == 1552
            && a.predict == 595
            && a.joint == 1001;
        self.check_sessions(physical);
        Ok(())
    }
}

fn same_replay(actual: &Value, expected: &Value) -> bool {
    actual["packets"] == expected["packets"]
        && actual["final_fingerprint"] == expected["final_fingerprint"]
}

fn find<'a>(cases: &'a [Value], id: &str, missing: &'static str) -> AnyResult<&'a Value> {
    cases.iter().find(|c| c["id"] == id).context(missing)
}

pub(super) fn rnnt() -> AnyResult<()> {
    let standard = manifest("GIGASTT_V4_STREAM_ORACLE")?;
    let alternate = manifest("GIGASTT_V4_STREAM_ALTERNATE")?;
    let output = PathBuf::from(var("GIGASTT_V4_STREAM_OUTPUT")?);
    let pack = PathBuf::from(var("GIGASTT_V4_STREAM_PACK")?);
    let mkl = PathBuf::from(var("GIGASTT_V4_STREAM_MKL")?);
    let cases = array(&standard["cases"])?;
    ensure!(cases.len() == 19, "expected exact nineteen standard cases");
    let alt_cases = array(&alternate["cases"])?;
    ensure!(
        alt_cases.len() == 1,
        "expected one alternate partition oracle"
    );
    let alt = &alt_cases[0];
    ensure!(
        alt["source_id"] == "ru_short" && alt["future_context_ms"] == 320,
        "alternate source/profile"
    );
    let mut suite = Suite::load(StreamProfile::V4, &pack, &mkl, output)?;
    let result = suite.bilingual(cases, alt);
    suite.complete(
        result,
        "one or more frozen native streaming parity checks failed",
    )
}

pub(super) fn multilingual() -> AnyResult<()> {
    let standard = manifest("GIGASTT_MULTILINGUAL_STREAM_ORACLE")?;
    let output = PathBuf::from(var("GIGASTT_MULTILINGUAL_STREAM_OUTPUT")?);
    let pack = PathBuf::from(var("GIGASTT_MULTILINGUAL_STREAM_PACK")?);
    let mkl = PathBuf::from(var("GIGASTT_V4_STREAM_MKL")?);
    let cases = array(&standard["cases"])?;
    let ids = cases
        .iter()
        .map(|c| string(&c["id"]))
        .collect::<AnyResult<Vec<_>>>()?;
    ensure!(
        ids == [
            "ru_auto_160",
            "en_en_320",
            "kk_kz_640",
            "ky_ky_160",
            "uz_uz_320",
            "mix_ru_en_640",
            "mix_auto_640",
            "en_en_alt_320",
            "en_ru_interleaved_320",
            "en_ru_reset_320"
        ],
        "exact conditioned oracle inventory required"
    );
    let mut suite = Suite::load(StreamProfile::Multilingual, &pack, &mkl, output)?;
    let result = suite.conditioned(cases);
    suite.complete(
        result,
        "one or more frozen native conditioned streaming parity checks failed",
    )
}

pub(super) fn ctc() -> AnyResult<()> {
    let standard = manifest("GIGASTT_V4_CTC_STREAM_ORACLE")?;
    let pack = PathBuf::from(var("GIGASTT_V4_CTC_STREAM_PACK")?);
    let mkl = PathBuf::from(var("GIGASTT_V4_STREAM_MKL")?);
    let output = PathBuf::from(var("GIGASTT_V4_CTC_STREAM_OUTPUT")?);
    let cases = array(&standard["cases"])?;
    ensure!(cases.len() == 16, "expected fixed sixteen CTC cases");
    let mut suite = Suite::load(StreamProfile::Ctc, &pack, &mkl, output)?;
    let left = "ctx160-ru_short";
    let right = "ctx640-negation";
    let a = find(cases, left, "missing interleave source")?;
    let b = find(cases, right, "missing interleave source")?;
    let a = suite.run(a, V4StreamingStyles::Both, left)?;
    let b = suite.run(b, V4StreamingStyles::Both, right)?;
    suite.interleave((left, a), (right, b))?;
    suite.replay(cases)?;
    let actual = &suite.actual;
    suite.pass &= exact_counts(actual, [526, 32, 183, 1743, 366])
        && actual.feature == 463
        && actual.physical == 1840
        && suite.counts.snapshot() == [463, 183, 183, 183, 0, 183, 0]
        && suite.engine.active.load(Ordering::Acquire) == 0
        && suite.engine.request.try_lock().is_some()
        && suite.summaries.len() == 16;
    write_json(
        &suite.output.join("completion.json"),
        &json!({"pass":suite.pass,"counts":actual.value(),"physical":suite.counts.snapshot(),"cases":suite.summaries,"pack_identity":suite.engine.pack_identity()}),
    )?;
    ensure!(
        suite.pass,
        "frozen native CTC streaming parity gates failed"
    );
    Ok(())
}
