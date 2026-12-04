//! Verification-only ABI around the release's public raw PCMU consumer.

use gigastt_core::inference::audio::{TelephonyCodec, decode_telephony_raw};
use std::hint::black_box;
use std::sync::OnceLock;

const PAYLOAD: &[u8; 24_000] =
    include_bytes!("../tests/fixtures/telephony/g711_mulaw_benchmark.ulaw");
const RATE: u32 = 8_000;
const EXPECTED_SAMPLES: usize = 47_996;
static ORACLE: OnceLock<Option<Vec<f32>>> = OnceLock::new();

fn checked_decode() -> Option<Vec<f32>> {
    let pcm = decode_telephony_raw(black_box(PAYLOAD), TelephonyCodec::Pcmu, RATE).ok()?;
    (pcm.len() == EXPECTED_SAMPLES).then_some(pcm)
}

fn oracle() -> Option<&'static [f32]> {
    ORACLE.get_or_init(checked_decode).as_deref()
}

// SAFETY: The diagnostic loads this symbol through its own RTLD_LOCAL handle.
// The ABI accepts only integer values and never transfers pointers or ownership.
#[unsafe(no_mangle)]
pub extern "C" fn g711_pair_run(calls: u32) -> i32 {
    if !(1..=64).contains(&calls) {
        return -1;
    }
    for _ in 0..calls {
        let Some(pcm) = checked_decode() else {
            return -2;
        };
        drop(black_box(pcm));
    }
    calls as i32
}

// SAFETY: The symbol is resolved through the individual local library handle.
#[unsafe(no_mangle)]
pub extern "C" fn g711_pair_len() -> i32 {
    oracle().map_or(-1, |pcm| pcm.len() as i32)
}

// SAFETY: Fixed-width integer ABI, with a u64 wide enough for any f32 bits.
// Out-of-bounds indices return a sentinel outside the complete u32 domain.
#[unsafe(no_mangle)]
pub extern "C" fn g711_pair_bits(index: u32) -> u64 {
    oracle()
        .and_then(|pcm| pcm.get(index as usize))
        .map_or(u64::MAX, |sample| u64::from(sample.to_bits()))
}
