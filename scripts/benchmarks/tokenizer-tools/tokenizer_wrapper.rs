//! Diagnostic-only C ABI around the actual synthetic tokenizer workload.
use gigastt_core::inference::tokenizer::Tokenizer;
use std::hint::black_box;
use std::sync::OnceLock;

struct Workload {
    tokenizer: Tokenizer,
    short: Vec<usize>,
    long: Vec<usize>,
}

static WORK: OnceLock<Workload> = OnceLock::new();

fn ids(vocab_size: usize, len: usize) -> Vec<usize> {
    let mut rng: u32 = 0xDEAD_BEEF;
    (0..len)
        .map(|_| {
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (rng as usize) % vocab_size
        })
        .collect()
}

fn workload() -> &'static Workload {
    WORK.get_or_init(|| {
        let tokenizer = Tokenizer::synthetic();
        let vocab_size = tokenizer.vocab_size();
        Workload {
            tokenizer,
            short: ids(vocab_size, 64),
            long: ids(vocab_size, 1024),
        }
    })
}

fn sequence(work: &Workload, len: u32) -> Option<&[usize]> {
    match len {
        64 => Some(&work.short),
        1024 => Some(&work.long),
        _ => None,
    }
}

// No Rust allocations, pointers or ownership cross the ABI. Symbols are
// deliberately scoped to the diagnostic loader's individual library handles.
#[unsafe(no_mangle)]
pub extern "C" fn crossover_vocab() -> u32 {
    workload().tokenizer.vocab_size() as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn crossover_output_len(len: u32) -> i32 {
    let work = workload();
    sequence(work, len).map_or(-1, |ids| work.tokenizer.decode(ids).len() as i32)
}

#[unsafe(no_mangle)]
pub extern "C" fn crossover_output_byte(len: u32, index: u32) -> i32 {
    let work = workload();
    sequence(work, len)
        .and_then(|ids| {
            work.tokenizer
                .decode(ids)
                .as_bytes()
                .get(index as usize)
                .copied()
        })
        .map_or(-1, i32::from)
}

fn edge_ids(case: u32) -> Option<&'static [usize]> {
    match case {
        0 => Some(&[]),
        1 => Some(&[36, 35, 37, 1000, usize::MAX]),
        2 => Some(&[32, 34, 33, 36, 35, 37]),
        3 => Some(&[0, 31, 32, 33, 34, 35, 36, 37, 1000]),
        _ => None,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn crossover_edge_len(case: u32) -> i32 {
    edge_ids(case).map_or(-1, |ids| workload().tokenizer.decode(ids).len() as i32)
}

#[unsafe(no_mangle)]
pub extern "C" fn crossover_edge_byte(case: u32, index: u32) -> i32 {
    edge_ids(case)
        .and_then(|ids| {
            workload()
                .tokenizer
                .decode(ids)
                .as_bytes()
                .get(index as usize)
                .copied()
        })
        .map_or(-1, i32::from)
}

#[unsafe(no_mangle)]
pub extern "C" fn crossover_run(len: u32, batches: u32, extra_every: u32) -> i32 {
    let work = workload();
    let Some(ids) = sequence(work, len) else {
        return -1;
    };
    if batches == 0 || batches > 4096 || !matches!(extra_every, 0 | 4 | 12 | 32) {
        return -1;
    }
    // Compute the exact call-count perturbation once, before the hot loop.
    // Both arms then execute the same loop body; only its bound differs.
    let total_calls = batches
        + if extra_every == 0 {
            0
        } else {
            batches / extra_every
        };
    for _ in 0..total_calls {
        black_box(work.tokenizer.decode(black_box(ids)));
    }
    total_calls as i32
}
