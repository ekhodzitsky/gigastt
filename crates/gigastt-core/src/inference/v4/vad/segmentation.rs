//! Pinned author hysteresis, minimum-probability splitting and source rounding.

use anyhow::{Context, Result, ensure};

use super::{GigaamVadSegment, MAX_SEGMENT_SAMPLES, RATE, STEP_SECONDS};

const HIGH: f64 = 0.5;
const LOW: f64 = 0.35;
const MIN_SPEECH: f64 = 0.1;
const MIN_SILENCE: f64 = 0.1;
const MERGE_GAP: f64 = 0.7;
const PAD: f64 = 0.2;
pub(super) const MAX_SEGMENT_SECONDS: f64 = 30.0;

pub(super) fn speech_intervals(probs: &[f32], duration: f64) -> Vec<(f64, f64)> {
    let silence_steps = (MIN_SILENCE / STEP_SECONDS - 1e-9).ceil() as usize;
    let steps_per_sec = 1.0 / STEP_SECONDS;
    let mut speech = Vec::new();
    let mut start = None;
    let mut pending_end = None;

    for (step, &p) in probs.iter().enumerate() {
        // The author widens float32 via Python ndarray.tolist before comparison.
        let p = f64::from(p);
        if p >= HIGH {
            pending_end = None;
            start.get_or_insert(step);
            continue;
        }
        if p < LOW
            && let Some(first) = start
        {
            let last = *pending_end.get_or_insert(step);
            if step - last + 1 >= silence_steps {
                if (last - first) as f64 * STEP_SECONDS > MIN_SPEECH {
                    speech.push((first as f64 / steps_per_sec, last as f64 / steps_per_sec));
                }
                start = None;
                pending_end = None;
            }
        }
    }
    if let Some(first) = start {
        let first = first as f64 / steps_per_sec;
        if duration - first > MIN_SPEECH {
            speech.push((first, duration));
        }
    }
    speech
}

fn min_probability_cuts(start: f64, end: f64, probs: &[f32], cuts: &mut Vec<f64>) -> Result<()> {
    let steps_per_sec = 1.0 / STEP_SECONDS;
    let limit = MAX_SEGMENT_SECONDS - (2.0 * PAD).max(MERGE_GAP) - 1e-3;
    let margin = 0.1 * MAX_SEGMENT_SECONDS;
    if end - start <= limit {
        return Ok(());
    }
    let parts = ((end - start) / limit).ceil();
    let lo = ((start + margin) * steps_per_sec - 1e-9).ceil() as usize;
    let hi = ((end - margin) * steps_per_sec - 1e-9).ceil() as usize;
    let mut minimum: Option<(usize, f32)> = None;
    for step in lo..hi {
        let at = step as f64 / steps_per_sec;
        if ((at - start) / limit).ceil() + ((end - at) / limit).ceil() != parts {
            continue;
        }
        let p = *probs
            .get(step)
            .context("VAD cut outside the probability grid")?;
        if minimum.is_none_or(|(_, best)| p < best) {
            minimum = Some((step, p));
        }
    }
    if let Some((step, _)) = minimum {
        let at = step as f64 / steps_per_sec;
        min_probability_cuts(start, at, probs, cuts)?;
        cuts.push(at);
        min_probability_cuts(at, end, probs, cuts)?;
    } else {
        cuts.extend((1..parts as usize).map(|q| start + (end - start) * q as f64 / parts));
    }
    Ok(())
}

pub(super) fn segments(probs: &[f32], samples: usize) -> Result<Vec<GigaamVadSegment>> {
    ensure!(
        probs.iter().all(|p| (0.0..=1.0).contains(p)),
        "invalid VAD probability"
    );
    let duration = samples as f64 / RATE as f64;
    let mut unmerged = Vec::new();
    for (start, end) in speech_intervals(probs, duration) {
        let mut cuts = Vec::new();
        min_probability_cuts(start, end, probs, &mut cuts)?;
        let mut previous = start;
        for cut in cuts.into_iter().chain([end]) {
            unmerged.push((previous, cut));
            previous = cut;
        }
    }

    let mut plan = Vec::new();
    for group in unmerged.chunk_by(|left, right| right.0 - left.1 <= MERGE_GAP + 1e-9) {
        append_group(&mut plan, group, samples)?;
    }
    Ok(plan)
}

fn append_group(
    plan: &mut Vec<GigaamVadSegment>,
    group: &[(f64, f64)],
    samples: usize,
) -> Result<()> {
    let mut add = |start: f64, end: f64| -> Result<()> {
        let start = (start * RATE as f64).round_ties_even() as usize;
        let end = (end * RATE as f64).round_ties_even() as usize;
        ensure!(
            plan.last().is_none_or(|p| p.end <= start)
                && start < end
                && end <= samples
                && end - start <= MAX_SEGMENT_SAMPLES,
            "VAD segment is unordered, outside source or exceeds 30 seconds"
        );
        plan.push(GigaamVadSegment { start, end });
        Ok(())
    };
    let mut start = (group[0].0 - PAD).max(0.0);
    let end = (group[group.len() - 1].1 + PAD).min(samples as f64 / RATE as f64);
    let mut remaining = group;
    while end - start > MAX_SEGMENT_SECONDS + 1e-9 {
        let (middle, next) = pause_split(remaining, start)?;
        add(start, middle)?;
        start = middle;
        remaining = &remaining[next..];
    }
    add(start, end)
}

fn pause_split(group: &[(f64, f64)], start: f64) -> Result<(f64, usize)> {
    // Match the author's tuple-max: pause, midpoint, then later index.
    let mut best = None;
    for (i, pair) in group.windows(2).enumerate() {
        let left = pair[0].1;
        let right = pair[1].0;
        let middle = (left + right) / 2.0;
        if middle - start > MAX_SEGMENT_SECONDS + 1e-9 {
            break;
        }
        let item = (right - left, middle, i + 1);
        if best.is_none_or(|b| item > b) {
            best = Some(item);
        }
    }
    let (_, middle, next) = best.context("no duration-safe VAD split")?;
    Ok((middle, next))
}
