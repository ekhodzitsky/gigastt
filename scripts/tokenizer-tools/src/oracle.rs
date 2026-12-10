//! Independent synthetic tokenizer oracle for output qualification.
pub(crate) const EDGE_IDS: [&[u64]; 4] = [
    &[],
    &[36, 35, 37, 1000, u64::MAX],
    &[32, 34, 33, 36, 35, 37],
    &[0, 31, 32, 33, 34, 35, 36, 37, 1000],
];

pub(crate) fn oracle_ids(ids: &[u64]) -> Vec<u8> {
    let mut tokens = ('а'..='я').map(|ch| ch.to_string()).collect::<Vec<_>>();
    tokens.extend(["▁привет", "▁мир", "▁", "<unk>", "<blk>"].map(str::to_owned));
    let mut pieces = String::new();
    for id in ids {
        if let Some(token) = tokens
            .get(*id as usize)
            .filter(|token| !matches!(token.as_str(), "<unk>" | "<blk>"))
        {
            pieces.push_str(token);
        }
    }
    pieces.replace('▁', " ").trim().as_bytes().to_vec()
}

pub(crate) fn oracle(length: u32) -> Vec<u8> {
    let mut rng = 0xDEAD_BEEFu32;
    let ids = (0..length)
        .map(|_| {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            u64::from(rng % 37)
        })
        .collect::<Vec<_>>();
    oracle_ids(&ids)
}
