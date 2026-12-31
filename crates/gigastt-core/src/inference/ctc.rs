//! Greedy and prefix beam CTC decoding for the GigaAM Multilingual CTC head.
//!
//! Unlike the RNN-T path (encoder + prediction network + joiner), the CTC head is
//! a single encoder that emits per-frame class log-probabilities. Greedy CTC
//! decode = per-frame argmax over the vocab, collapse consecutive repeats (a blank
//! between two identical labels breaks the run and keeps both), then drop blanks.
//!
//! `log_probs` is the encoder output `[1, T', V]` read row-major, so frame `t`'s
//! logits are `log_probs[t*V .. (t+1)*V]` — **frame-major**: `T'` is the outer
//! axis, the vocab the inner. This differs from the RNN-T encoder's channels-first
//! `[1, D, T]` layout (see [`super::decode::extract_encoder_frame`]).

use super::WordInfo;
use super::bias::{BiasPath, Biaser};
use super::decode::{TokenInfo, argmax, token_confidence};
use super::token_format::TokenFormatter;
use super::tokenizer::Tokenizer;

type Abort<'a> = Option<&'a (dyn Fn() -> bool + Sync)>;
type Beam = Vec<(Vec<usize>, Hypothesis)>;

/// Frame-major encoder output. Ignore padding and any incomplete trailing row.
pub(super) struct Frames<'a> {
    logits: &'a [f32],
    count: usize,
    vocab: usize,
    blank: usize,
}

impl<'a> Frames<'a> {
    pub(super) fn new(logits: &'a [f32], count: usize, vocab: usize, blank: usize) -> Self {
        Self {
            logits,
            count,
            vocab,
            blank,
        }
    }

    fn rows(&self, abort: Abort<'a>) -> impl Iterator<Item = &'a [f32]> {
        self.logits
            .chunks_exact(self.vocab)
            .take(self.count)
            .take_while(move |_| !abort.is_some_and(|stop| stop()))
    }

    /// Only prefix search has continuation state for hotwords.
    pub(super) fn decode(&self, biaser: Option<&Biaser>, abort: Abort<'a>) -> Vec<TokenInfo> {
        match biaser {
            Some(biaser) => self.beam(biaser, abort, &mut ()),
            None => self.greedy(abort),
        }
    }

    fn greedy(&self, abort: Abort<'a>) -> Vec<TokenInfo> {
        if self.vocab == 0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut prev = None;
        for (frame_index, row) in self.rows(abort).enumerate() {
            let id = argmax(row, self.blank);
            // A blank between identical labels breaks the run.
            if prev.replace(id) != Some(id) && id != self.blank {
                out.push(TokenInfo {
                    token_id: id,
                    frame_index,
                    confidence: token_confidence(row, id),
                });
            }
        }
        out
    }

    fn beam(
        &self,
        biaser: &Biaser,
        abort: Abort<'a>,
        observer: &mut impl BeamObserver,
    ) -> Vec<TokenInfo> {
        if self.vocab == 0 {
            return Vec::new();
        }
        let mut beams = vec![(Vec::new(), Hypothesis::empty())];
        let mut lp = vec![0.0; self.vocab];
        let mut candidates = Vec::new();
        for (index, row) in self.rows(abort).enumerate() {
            log_softmax(row, &mut lp);
            let frame = Frame {
                index,
                lp: &lp,
                blank: self.blank,
                biaser,
            };
            let mut next = frame.expand(&beams, &mut candidates);
            observer.frame(candidates.len(), &next);
            if next.is_empty() {
                break;
            }
            next.sort_by(|a, b| b.1.total().total_cmp(&a.1.total()));
            next.truncate(BEAM_WIDTH);
            beams = next;
        }

        beams
            .into_iter()
            .max_by(|a, b| a.1.settled_total().total_cmp(&b.1.settled_total()))
            .map(|(_, hyp)| hyp.tokens)
            .unwrap_or_default()
    }
}

/// Hypotheses kept per frame by [`Frames::beam`].
///
/// Small on purpose: the vocabulary is 71 classes and biasing needs breadth
/// only where a hotword competes with what the model heard, not everywhere.
const BEAM_WIDTH: usize = 8;

/// Acoustic candidates considered per frame before hotword continuations are
/// added. Everything below this rank is too unlikely to survive pruning anyway.
const BEAM_TOP_K: usize = 6;

/// `ln(exp(a) + exp(b))`, stable for the log-domain accumulation below.
fn log_add_exp(a: f32, b: f32) -> f32 {
    if a == f32::NEG_INFINITY {
        return b;
    }
    if b == f32::NEG_INFINITY {
        return a;
    }
    let (hi, lo) = if a > b { (a, b) } else { (b, a) };
    hi + (lo - hi).exp().ln_1p()
}

/// One prefix under consideration, with the two probabilities CTC prefix search
/// has to keep apart: paths that end in a blank and paths that end in the
/// prefix's own last label. Collapsing them would lose the distinction between
/// "aa" written as one label and as two.
struct Hypothesis {
    /// Log-probability of paths reaching this prefix and ending in blank.
    p_blank: f32,
    /// Log-probability of paths reaching this prefix and ending in its last label.
    p_nonblank: f32,
    /// Emitted labels with the frame and confidence that produced them; word
    /// timestamps downstream are built from these, so a prefix has to carry its
    /// alignment rather than just its text.
    tokens: Vec<TokenInfo>,
    /// Where this hypothesis sits in the hotword trie.
    bias: BiasPath,
    /// Probability of the contribution that supplied `tokens` and `bias`. When
    /// two extensions land on the same prefix, the better-supported alignment
    /// is the one worth keeping.
    anchor: f32,
}

impl Hypothesis {
    // Empty prefix reached by a blank-only path with probability one.
    fn empty() -> Self {
        Self {
            p_blank: 0.0,
            p_nonblank: f32::NEG_INFINITY,
            tokens: Vec::new(),
            bias: BiasPath::default(),
            anchor: 0.0,
        }
    }

    fn total(&self) -> f32 {
        log_add_exp(self.p_blank, self.p_nonblank)
    }

    /// Score with any un-earned hotword boost taken back.
    ///
    /// Pruning uses [`Self::total`], boost included — that credit is what keeps
    /// a half-matched phrase alive long enough to finish. Choosing the winner
    /// uses this instead: a hypothesis still inside a phrase when the audio ran
    /// out never finished it, and paying it for the attempt is how a glossary
    /// starts inventing words that were not said.
    fn settled_total(&self) -> f32 {
        self.total() - self.bias.pending()
    }
}

/// A separate profiling instantiation can observe frame bounds. The production
/// unit observer is statically dispatched and optimized out of normal decoding.
trait BeamObserver {
    fn frame(&mut self, _candidates: usize, _next: &[(Vec<usize>, Hypothesis)]) {}
}
impl BeamObserver for () {}

struct Frame<'a> {
    index: usize,
    lp: &'a [f32],
    blank: usize,
    biaser: &'a Biaser,
}

impl Frame<'_> {
    fn expand(&self, beams: &Beam, candidates: &mut Vec<usize>) -> Beam {
        self.candidates(beams, candidates);
        let mut next = Vec::new();
        for prefix in beams {
            for &token in candidates.iter() {
                self.advance(prefix, token, &mut next);
            }
        }
        next
    }

    fn candidates(&self, beams: &Beam, out: &mut Vec<usize>) {
        out.clear();
        top_k_into(self.lp, BEAM_TOP_K, out);
        if !out.contains(&self.blank) {
            out.push(self.blank);
        }
        // Glossary continuations may fall below the acoustic cut or belong to another vocabulary.
        for (_, hyp) in beams {
            self.biaser.continuations(hyp.bias, out);
        }
        out.retain(|&c| c < self.lp.len());
        out.sort_unstable();
        out.dedup();
    }

    fn advance(&self, (labels, hyp): &(Vec<usize>, Hypothesis), token: usize, next: &mut Beam) {
        let lp = self.lp[token];
        if lp == f32::NEG_INFINITY {
            return;
        }
        if token == self.blank {
            merge(next, labels, hyp, Emission::Blank(hyp.total() + lp));
            return;
        }
        // A repeat can extend the prefix only after an intervening blank.
        let prior = if labels.last() == Some(&token) {
            merge(next, labels, hyp, Emission::Repeat(hyp.p_nonblank + lp));
            hyp.p_blank
        } else {
            hyp.total()
        };
        let (bonus, bias) = self.biaser.score_token(hyp.bias, token);
        let extension = Extension {
            token: TokenInfo {
                token_id: token,
                frame_index: self.index,
                confidence: lp.exp(),
            },
            p: prior + lp + bonus,
            bias,
        };
        extension.merge(next, labels, hyp);
    }
}

/// A contribution to a prefix that emits no new label.
enum Emission {
    /// Path ends in blank.
    Blank(f32),
    /// Path ends in the prefix's own last label.
    Repeat(f32),
}

/// Fold a same-prefix contribution into `next`.
fn merge(next: &mut Beam, labels: &[usize], from: &Hypothesis, emission: Emission) {
    let slot = match next.iter_mut().find(|(l, _)| l == labels) {
        Some((_, hyp)) => hyp,
        None => {
            next.push((
                labels.to_vec(),
                Hypothesis {
                    p_blank: f32::NEG_INFINITY,
                    p_nonblank: f32::NEG_INFINITY,
                    tokens: from.tokens.clone(),
                    bias: from.bias,
                    anchor: from.anchor,
                },
            ));
            &mut next.last_mut().expect("just pushed").1
        }
    };
    match emission {
        Emission::Blank(p) => slot.p_blank = log_add_exp(slot.p_blank, p),
        Emission::Repeat(p) => slot.p_nonblank = log_add_exp(slot.p_nonblank, p),
    }
}

struct Extension {
    token: TokenInfo,
    p: f32,
    bias: BiasPath,
}

impl Extension {
    fn alignment(&self, from: &Hypothesis) -> Vec<TokenInfo> {
        let mut tokens = Vec::with_capacity(from.tokens.len() + 1);
        tokens.extend_from_slice(&from.tokens);
        tokens.push(self.token.clone());
        tokens
    }

    // Keep the best-supported alignment when contributions share a prefix.
    fn merge(self, next: &mut Beam, labels: &[usize], from: &Hypothesis) {
        let p = self.p;
        if p == f32::NEG_INFINITY {
            return;
        }
        let mut extended = Vec::with_capacity(labels.len() + 1);
        extended.extend_from_slice(labels);
        extended.push(self.token.token_id);
        match next.iter_mut().find(|(l, _)| *l == extended) {
            Some((_, hyp)) => {
                hyp.p_nonblank = log_add_exp(hyp.p_nonblank, p);
                if p > hyp.anchor {
                    hyp.tokens = self.alignment(from);
                    hyp.bias = self.bias;
                    hyp.anchor = p;
                }
            }
            None => next.push((
                extended,
                Hypothesis {
                    p_blank: f32::NEG_INFINITY,
                    p_nonblank: p,
                    tokens: self.alignment(from),
                    bias: self.bias,
                    anchor: p,
                },
            )),
        }
    }
}
/// Normalize one frame of encoder output into log-probabilities.
fn log_softmax(row: &[f32], out: &mut [f32]) {
    let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = row.iter().map(|&l| (l - max).exp()).sum();
    let log_sum = max + sum.ln();
    for (o, &l) in out.iter_mut().zip(row) {
        *o = l - log_sum;
    }
}

/// Indices of the `k` largest values in `lp`, appended to `out`.
fn top_k_into(lp: &[f32], k: usize, out: &mut Vec<usize>) {
    let mut idx: Vec<usize> = (0..lp.len()).collect();
    let k = k.min(idx.len());
    idx.select_nth_unstable_by(k.saturating_sub(1), |&a, &b| lp[b].total_cmp(&lp[a]));
    out.extend_from_slice(&idx[..k]);
}

/// Group decoded character or BPE tokens into words with timestamps and confidence.
///
/// A standalone `▁` separates words; a BPE token such as `▁Привет` starts
/// a word and carries lexical content. The shared formatter handles both.
pub(crate) fn ctc_tokens_to_words(
    tokenizer: &Tokenizer,
    tokens: &[TokenInfo],
    frame_offset: usize,
) -> Vec<WordInfo> {
    TokenFormatter::tokens_to_words(tokenizer, tokens, frame_offset)
}

/// Private benchmark access; not part of the stable library API.
#[cfg(feature = "__internals")]
pub mod profile;

#[cfg(test)]
mod tests;
