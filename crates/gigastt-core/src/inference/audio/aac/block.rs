//! Selected-channel PCM for one logical resampler batch.
use super::{BATCH_FRAMES, ChannelSelect};
use syom::{AacError, Frame};

pub(in super::super) struct AacBlock {
    pub(in super::super) frames: usize,
    pub(in super::super) samples: Vec<f32>,
    pub(super) rate: u32,
    pub(super) channels: usize,
}

impl AacBlock {
    /// Report a complete logical block without deciding how its producer pauses.
    pub(super) fn append(
        batch: &mut Option<Self>,
        frame: Frame<'_>,
        channel: ChannelSelect,
    ) -> syom::Result<bool> {
        let block = batch.get_or_insert_with(|| Self {
            frames: 0,
            samples: Vec::with_capacity(BATCH_FRAMES),
            rate: frame.sample_rate,
            channels: frame.planar.len(),
        });
        if (block.rate, block.channels) != (frame.sample_rate, frame.planar.len()) {
            return Err(AacError::decode("AAC rate or channel count changed"));
        }
        block.frames += frame.samples;
        append_plane(&mut block.samples, &frame, channel);
        Ok(block.frames >= BATCH_FRAMES)
    }
}

pub(super) fn append_plane(out: &mut Vec<f32>, frame: &Frame<'_>, channel: ChannelSelect) {
    match channel {
        ChannelSelect::One(index) => {
            if let Some(plane) = frame.planar.get(index) {
                out.extend_from_slice(plane);
            }
        }
        ChannelSelect::Mono => append_mono_planes(out, frame.planar),
    }
}

// Preserve the existing add-then-divide order, with one output pass for stereo.
// Unequal planes retain the defensive historical zip behavior.
pub(super) fn append_mono_planes(out: &mut Vec<f32>, planes: &[&[f32]]) {
    if let [mono] = planes {
        out.extend_from_slice(mono);
        return;
    }
    if let [left, right] = planes
        && left.len() == right.len()
    {
        out.extend(left.iter().zip(*right).map(|(a, b)| (*a + *b) / 2.0));
        return;
    }
    let Some(first) = planes.first() else { return };
    let start = out.len();
    out.extend_from_slice(first);
    for plane in planes.iter().skip(1) {
        for (sample, value) in out[start..].iter_mut().zip(plane.iter()) {
            *sample += value;
        }
    }
    let count = planes.len() as f32;
    for sample in &mut out[start..] {
        *sample /= count;
    }
}
