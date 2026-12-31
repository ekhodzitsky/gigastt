//! Track graph calls independently of the decoder's own traces.
use super::*;
#[derive(Default)]
pub(super) struct Counts {
    pub(super) api: usize,
    pub(super) feature: usize,
    pub(super) front: usize,
    pub(super) valid: usize,
    pub(super) physical: usize,
    pub(super) heads: usize,
    pub(super) predict: usize,
    pub(super) joint: usize,
    pub(super) noop: usize,
    pub(super) trace_bytes: u64,
    pub(super) conditioned: bool,
}
impl Counts {
    pub(super) fn record(&mut self, p: &V4StreamingPacket, bytes: u64) {
        self.api += 1;
        self.feature += usize::from(!p.trace.new_mel.is_empty());
        self.front += usize::from(p.trace.valid_encoded > 0);
        self.valid += p.trace.valid_encoded;
        self.physical += p.trace.physical_encoded;
        for h in [&p.e2e, &p.raw].into_iter().flatten() {
            self.heads += usize::from(p.trace.valid_encoded > 0);
            self.predict += h.trace.predictor_inputs.len();
            self.joint += h.trace.joint_inputs.len();
        }
        self.trace_bytes += bytes;
    }
    pub(super) fn value(&self) -> Value {
        json!({"api":self.api,"preprocessor":self.feature,"frontend":self.front,"step":self.front,"valid_encoded":self.valid,"physical_encoded":self.physical,"head_groups":self.heads,"predictors":self.predict,"joiners":self.joint,"scored_rows":self.joint*8,"noops":self.noop,"trace_bytes":self.trace_bytes})
    }
    pub(super) fn bound(&self) -> AnyResult<()> {
        if self.conditioned {
            ensure!(
                self.api <= 421
                    && self.front <= 187
                    && self.heads <= 374
                    && self.predict <= 12144
                    && self.joint <= 12144
                    && self.trace_bytes <= 3 * 1024 * 1024 * 1024,
                "frozen conditioned native call/trace cap exceeded"
            );
            return Ok(());
        }
        ensure!(
            self.api <= 1187
                && self.front <= 557
                && self.heads <= 1078
                && self.predict <= 91410
                && self.joint <= 91410
                && self.trace_bytes <= 8 * 1024 * 1024 * 1024,
            "frozen call/trace cap exceeded"
        );
        Ok(())
    }
}

#[derive(Default)]
pub(super) struct PhysicalCounts([AtomicUsize; 7]);
impl PhysicalCounts {
    pub(super) fn snapshot(&self) -> [usize; 7] {
        self.0.each_ref().map(|x| x.load(Ordering::Relaxed))
    }
    pub(super) fn delta(&self, previous: [usize; 7]) -> [usize; 7] {
        let current = self.snapshot();
        std::array::from_fn(|i| current[i] - previous[i])
    }
}
struct CountedSession {
    session: Box<dyn RuntimeSession>,
    counts: Arc<PhysicalCounts>,
    index: usize,
}
impl RuntimeSession for CountedSession {
    fn run(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>, crate::runtime::RuntimeError> {
        self.counts.0[self.index].fetch_add(1, Ordering::Relaxed);
        self.session.run(inputs)
    }
}

pub(super) fn instrument(
    engine: V4StreamingEngine,
    counts: &Arc<PhysicalCounts>,
) -> V4StreamingEngine {
    let wrap = |session, index| -> Box<dyn RuntimeSession> {
        Box::new(CountedSession {
            session,
            index,
            counts: counts.clone(),
        })
    };
    let wrap_head = |head, index| match head {
        StreamHead::Rnnt(head) => StreamHead::Rnnt(Box::new(Head {
            tokenizer: head.tokenizer,
            predictor: wrap(head.predictor, index),
            joiner: wrap(head.joiner, index + 1),
        })),
        StreamHead::Ctc(head) => StreamHead::Ctc(CtcHead {
            vocabulary: head.vocabulary,
            scorer: wrap(head.scorer, index),
        }),
    };
    let acoustic = counts.clone();
    V4StreamingEngine {
        mel: Box::new(move |pcm| {
            acoustic.0[0].fetch_add(1, Ordering::Relaxed);
            (engine.mel)(pcm)
        }),
        front: wrap(engine.front, 1),
        step: wrap(engine.step, 2),
        e2e: wrap_head(engine.e2e, 3),
        raw: wrap_head(engine.raw, 5),
        ..engine
    }
}

pub(super) fn exact_counts(c: &Counts, expected: [usize; 5]) -> bool {
    [c.api, c.noop, c.front, c.valid, c.heads] == expected
}
