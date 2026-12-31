//! Bit-exact native output for comparing AAC producers.
use super::AacBlock;
use anyhow::Result;
use syom::AacError;

pub(super) type Block = (usize, u32, usize, Vec<u32>);
pub(super) type Outcome = (Vec<Block>, Option<String>);
pub(super) fn block(block: AacBlock) -> Block {
    (
        block.frames,
        block.rate,
        block.channels,
        block.samples.into_iter().map(f32::to_bits).collect(),
    )
}
pub(super) fn error_tag(error: anyhow::Error) -> String {
    error
        .downcast_ref::<AacError>()
        .map_or_else(|| format!("{error:?}"), |e| format!("{e:?}"))
}
pub(super) fn collect(mut next: impl FnMut() -> Result<Option<AacBlock>>) -> Outcome {
    let mut blocks = Vec::new();
    loop {
        match next() {
            Ok(Some(value)) => blocks.push(block(value)),
            Ok(None) => return (blocks, None),
            Err(error) => return (blocks, Some(error_tag(error))),
        }
    }
}
