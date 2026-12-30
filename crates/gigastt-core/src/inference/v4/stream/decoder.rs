//! Decode each shared acoustic block with the selected RNNT or CTC head.
use super::*;

pub(super) struct Head {
    pub(super) tokenizer: V4Tokenizer,
    pub(super) predictor: Box<dyn RuntimeSession>,
    pub(super) joiner: Box<dyn RuntimeSession>,
}
impl Head {
    fn roles(style: TranscriptStyle) -> (Role, Role) {
        match style {
            TranscriptStyle::Raw => (Role::RawDecoder, Role::RawJoint),
            TranscriptStyle::E2e => (Role::E2eDecoder, Role::E2eJoint),
        }
    }
    pub(super) fn load_multilingual(
        pack: &QualifiedMultilingualStreamingPack,
        style: TranscriptStyle,
    ) -> AnyResult<Self> {
        let (predictor, joiner) = Self::roles(style);
        Ok(Self {
            tokenizer: V4Tokenizer::from_multilingual_streaming_pack(pack, style)?,
            predictor: load_multilingual_streaming_cpu(pack.read_graph_bytes(predictor)?)?,
            joiner: load_multilingual_streaming_cpu(pack.read_graph_bytes(joiner)?)?,
        })
    }
    pub(super) fn load(pack: &QualifiedV4StreamingPack, style: TranscriptStyle) -> AnyResult<Self> {
        let (predictor, joiner) = Self::roles(style);
        Ok(Self {
            tokenizer: V4Tokenizer::from_bytes(style, &pack.read_tokenizer_bytes(style)?)?,
            predictor: load_verified_streaming_cpu(pack.read_graph_bytes(predictor)?)?,
            joiner: load_verified_streaming_cpu(pack.read_graph_bytes(joiner)?)?,
        })
    }
}

pub(super) struct CtcHead {
    pub(super) vocabulary: Vec<String>,
    pub(super) scorer: Box<dyn RuntimeSession>,
}
impl CtcHead {
    pub(super) fn load(
        pack: &QualifiedV4CtcStreamingPack,
        style: TranscriptStyle,
    ) -> AnyResult<Self> {
        let role = match style {
            TranscriptStyle::Raw => CtcRole::RawCtc,
            TranscriptStyle::E2e => CtcRole::E2eCtc,
        };
        Ok(Self {
            vocabulary: pack
                .vocabulary(style)?
                .into_iter()
                .map(|c| c.to_string())
                .collect(),
            scorer: load_verified_ctc_streaming_cpu(pack.read_graph(role)?)?,
        })
    }
}
pub(super) enum StreamHead {
    Rnnt(Box<Head>),
    Ctc(CtcHead),
}
#[derive(Default)]
pub(super) struct CtcState {
    pub(super) previous: Option<usize>,
    pub(super) frame_offset: usize,
}
impl CtcState {
    pub(super) fn collapse(
        &mut self,
        scores: &[f32],
        classes: usize,
        delta: &mut V4StreamingDelta,
    ) -> AnyResult<()> {
        ensure!(
            classes > 1 && scores.len().is_multiple_of(classes),
            "invalid CTC logit geometry"
        );
        let blank = classes - 1;
        for (local, row) in scores.chunks_exact(classes).enumerate() {
            let id = decode::argmax_first(row);
            #[cfg(test)]
            delta.ctc_labels.push(id);
            if id != blank && self.previous != Some(id) {
                ensure!(
                    row[id] <= 0.0 && row[id].is_finite(),
                    "invalid CTC selected log probability"
                );
                delta.tokens.push(V4Token {
                    id,
                    frame: self.frame_offset + local,
                    confidence: f64::from(row[id]).exp(),
                });
            }
            self.previous = Some(id);
        }
        self.frame_offset += scores.len() / classes;
        Ok(())
    }
    fn advance(
        &mut self,
        head: &CtcHead,
        encoded: &Encoded,
        cancel: Option<&AtomicBool>,
    ) -> Result<V4StreamingDelta, GigasttError> {
        let mut delta = V4StreamingDelta::empty();
        let input = f32_tensor(&[1, CHANNELS, encoded.valid], encoded.data.clone())?;
        let outputs = run_session(head.scorer.as_ref(), &[input], cancel)?;
        let [scores]: [Tensor; 1] = outputs.try_into().map_err(|_| {
            inference_error(anyhow::anyhow!("expected one streaming CTC score tensor"))
        })?;
        let classes = head.vocabulary.len() + 1;
        let scores = f32_output(scores, &[1, encoded.valid, classes], "streaming CTC scores")
            .map_err(inference_error)?;
        self.collapse(&scores, classes, &mut delta)
            .map_err(inference_error)?;
        #[cfg(test)]
        {
            delta.ctc_log_probs = scores;
        }
        Ok(delta)
    }
}

pub(super) enum StreamDecoder {
    Rnnt(GreedyState),
    Ctc(CtcState),
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum WordStartAttribution {
    AuthorAlignment,
    MultilingualRawLexical,
}

pub(super) struct HeadState {
    pub(super) decoder: StreamDecoder,
    pub(super) tokens: Vec<V4Token>,
    pub(super) published: String,
    pub(super) published_words: usize,
    pub(super) evidence_confidence: Option<ConfidenceAccumulator>,
}
impl HeadState {
    pub(super) fn new(
        profile: StreamProfile,
        style: TranscriptStyle,
        word_start: WordStartAttribution,
    ) -> Self {
        Self {
            decoder: match profile.head() {
                PackHead::Rnnt => StreamDecoder::Rnnt(GreedyState::new(profile.blank(style))),
                PackHead::Ctc => StreamDecoder::Ctc(CtcState::default()),
            },
            tokens: Vec::new(),
            published: String::new(),
            published_words: 0,
            evidence_confidence: (word_start == WordStartAttribution::MultilingualRawLexical)
                .then(ConfidenceAccumulator::default),
        }
    }
    pub(super) fn frame_offset(&self) -> usize {
        match &self.decoder {
            StreamDecoder::Rnnt(state) => state.frame_offset,
            StreamDecoder::Ctc(state) => state.frame_offset,
        }
    }
    #[cfg(test)]
    pub(super) fn greedy(&self) -> &GreedyState {
        match &self.decoder {
            StreamDecoder::Rnnt(state) => state,
            StreamDecoder::Ctc(_) => panic!("expected RNNT oracle state"),
        }
    }
    pub(super) fn advance(
        &mut self,
        head: &StreamHead,
        style: TranscriptStyle,
        block: &Block<'_>,
    ) -> Result<V4StreamingDelta, GigasttError> {
        let delta = self.decode(head, style, block)?;
        self.tokens.extend_from_slice(&delta.tokens);
        self.publish(head, delta, block.final_samples)
    }
    fn decode(
        &mut self,
        head: &StreamHead,
        style: TranscriptStyle,
        block: &Block<'_>,
    ) -> Result<V4StreamingDelta, GigasttError> {
        let Some(encoded) = block.encoded else {
            return Ok(V4StreamingDelta::empty());
        };
        let cancel = block.cancel;
        let mismatch = || inference_error(anyhow::anyhow!("streaming decoder profile mismatch"));
        match (&mut self.decoder, head) {
            (StreamDecoder::Rnnt(state), StreamHead::Rnnt(head)) => {
                let predict = head.predictor.as_ref();
                let join = head.joiner.as_ref();
                let trajectory = match block.profile {
                    StreamProfile::V4 => {
                        decode::greedy_block(predict, join, encoded, state, cancel)
                    }
                    StreamProfile::Multilingual => decode::greedy_multilingual_block(
                        predict, join, encoded, style, state, cancel,
                    ),
                    StreamProfile::Ctc => return Err(mismatch()),
                }?;
                Ok(V4StreamingDelta {
                    tokens: trajectory.tokens,
                    #[cfg(test)]
                    trace: trajectory.trace,
                    ..V4StreamingDelta::empty()
                })
            }
            (StreamDecoder::Ctc(state), StreamHead::Ctc(head)) => {
                state.advance(head, encoded, cancel)
            }
            _ => Err(mismatch()),
        }
    }
}
pub(super) struct Block<'a> {
    pub(super) encoded: Option<&'a Encoded>,
    pub(super) profile: StreamProfile,
    pub(super) final_samples: Option<usize>,
    pub(super) cancel: Option<&'a AtomicBool>,
}
