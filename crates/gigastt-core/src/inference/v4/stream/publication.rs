//! Append completed words while preserving the original evidence intervals.
use super::*;

impl StreamHead {
    fn piece(&self, id: usize) -> AnyResult<&str> {
        match self {
            Self::Rnnt(head) => head.tokenizer.id_to_piece(id),
            Self::Ctc(head) => head
                .vocabulary
                .get(id)
                .map(String::as_str)
                .context("invalid CTC token ID"),
        }
    }
    // A literal space completes the previous word. A SentencePiece marker
    // belongs to the next word and must wait for its own boundary.
    fn completed_prefix<'a>(
        &self,
        tokens: &'a [V4Token],
        final_packet: bool,
    ) -> AnyResult<&'a [V4Token]> {
        if final_packet {
            return Ok(tokens);
        }
        for (index, token) in tokens.iter().enumerate().rev() {
            let piece = self.piece(token.id)?;
            if piece == " " {
                return Ok(&tokens[..=index]);
            }
            if piece.starts_with('▁') {
                return Ok(&tokens[..index]);
            }
        }
        Ok(&[])
    }

    fn text(&self, ids: &[usize]) -> AnyResult<String> {
        match self {
            Self::Rnnt(head) => head.tokenizer.decode(ids),
            Self::Ctc(_) => ids.iter().map(|id| self.piece(*id)).collect(),
        }
    }
}

impl HeadState {
    pub(super) fn publish(
        &mut self,
        head: &StreamHead,
        mut delta: V4StreamingDelta,
        final_samples: Option<usize>,
    ) -> Result<V4StreamingDelta, GigasttError> {
        // Blank-only packets leave the prefix unchanged until the final flush.
        if delta.tokens.is_empty() && final_samples.is_none() {
            return Ok(delta);
        }
        let tokens = head
            .completed_prefix(&self.tokens, final_samples.is_some())
            .map_err(inference_error)?;
        let ids: Vec<_> = tokens.iter().map(|token| token.id).collect();
        let text = head.text(&ids).map_err(inference_error)?;
        delta.text = text
            .strip_prefix(&self.published)
            .context("v4 streaming publication rewrites an earlier prefix")
            .map_err(inference_error)?
            .to_owned();
        let pieces: AnyResult<Vec<_>> = ids.into_iter().map(|id| head.piece(id)).collect();
        let pieces = pieces.map_err(inference_error)?;
        delta.words = self
            .new_words(&pieces, final_samples)
            .map_err(inference_error)?;
        self.published = text;
        self.published_words += delta.words.len();
        Ok(delta)
    }

    fn new_words(
        &mut self,
        pieces: &[&str],
        final_samples: Option<usize>,
    ) -> AnyResult<Vec<WordInfo>> {
        let tokens = &self.tokens[..pieces.len()];
        let frames: Vec<_> = tokens.iter().map(|token| token.frame).collect();
        let groups = group_word_spans_at(pieces.iter().copied(), &frames, |frame| {
            (frame < self.frame_offset()).then_some((
                frame as f64 * FRAME_SECONDS,
                (frame + 1) as f64 * FRAME_SECONDS,
            ))
        })?;
        ensure!(
            groups.len() >= self.published_words,
            "v4 streaming publication removes completed words"
        );
        let mut words = Vec::with_capacity(groups.len() - self.published_words);
        let mut previous_end = groups[..self.published_words].last().map(|(_, s)| s.end);
        for (word, span) in groups.into_iter().skip(self.published_words) {
            let end =
                final_samples.map_or(word.end, |n| word.end.min(n as f64 / SAMPLE_RATE as f64));
            let sum: f64 = tokens[span.clone()].iter().map(|t| t.confidence).sum();
            let confidence = (sum / span.len() as f64) as f32;
            let mut start = word.start;
            if let Some(evidence) = &mut self.evidence_confidence {
                evidence.add(confidence, start, end);
                start = lexical_start(pieces, &frames, previous_end, &span)
                    .map(|frame| frame as f64 * FRAME_SECONDS)
                    .filter(|&value| value <= end)
                    .unwrap_or(start);
            }
            words.push(WordInfo::new(word.text, start, end, confidence, None));
            previous_end = Some(span.end);
        }
        Ok(words)
    }
}

/// A bare delimiter sharing the preceding word's last lexical frame does not
/// establish the next word's onset. Require the following lexical piece to
/// supply its own later frame, and keep both pieces in the confidence span.
fn lexical_start(
    pieces: &[&str],
    frames: &[usize],
    previous_end: Option<usize>,
    current: &std::ops::Range<usize>,
) -> Option<usize> {
    let previous = current.start.checked_sub(1)?;
    let [delimiter, first, ..] = &pieces[current.clone()] else {
        return None;
    };
    let is_lexical = |piece: &str| {
        piece
            .strip_prefix('▁')
            .unwrap_or(piece)
            .chars()
            .next()
            .is_some_and(char::is_alphanumeric)
    };
    let first_frame = frames[current.start + 1];
    (previous_end? == current.start
        && *delimiter == "▁"
        && is_lexical(pieces[previous])
        && is_lexical(first)
        && frames[previous] == frames[current.start]
        && first_frame > frames[current.start])
        .then_some(first_frame)
}
