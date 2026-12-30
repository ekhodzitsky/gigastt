//! Matroska fixture elements shared by the AAC and Opus tests.
pub(in crate::inference::audio) fn element(id: u32, bytes: &[u8]) -> Vec<u8> {
    let ib = id.to_be_bytes();
    let start = ib.iter().position(|b| *b != 0).unwrap();
    let mut out = ib[start..].to_vec();
    let width = (1..=8)
        .find(|n| bytes.len() < ((1usize << (7 * n)) - 1))
        .unwrap();
    let size = (bytes.len() as u64 | (1u64 << (7 * width))).to_be_bytes();
    out.extend_from_slice(&size[8 - width..]);
    out.extend_from_slice(bytes);
    out
}

pub(in crate::inference::audio) fn num(id: u32, value: u64) -> Vec<u8> {
    element(id, &value.to_be_bytes())
}
