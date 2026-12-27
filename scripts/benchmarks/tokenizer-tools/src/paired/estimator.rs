//! Ratio of summed elapsed times with fixed CPython bootstrap draws.
use super::{BLOCKS, rng::PythonRandom};
use anyhow::{Context, Result, ensure};
use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};
use serde_json::{Value, json};

pub const DRAWS: usize = 20_000;
pub const LOWER_INDEX: usize = 499;
pub const UPPER_INDEX: usize = 19_500;
pub type Pair = (u128, u128);

fn ratio(a: u128, b: u128) -> f64 {
    // For ordinary ns totals both integers are exactly representable; the
    // rational path preserves Python's rounded integer-division semantics.
    const EXACT: u128 = 1 << 53;
    if a <= EXACT && b <= EXACT {
        return b as f64 / a as f64;
    }
    BigRational::new(BigInt::from(b), BigInt::from(a))
        .to_f64()
        .unwrap_or(f64::NAN)
}

fn totals(pairs: &[Pair]) -> Pair {
    pairs.iter().fold((0, 0), |(a, b), (x, y)| (a + x, b + y))
}

pub fn ratio_interval(pairs: &[Pair], seed: u64) -> Result<[f64; 3]> {
    ensure!(
        pairs.len() == BLOCKS
            && pairs.iter().all(|(a, b)| *a > 0
                && *b > 0
                && *a <= 2 * u128::from(u64::MAX)
                && *b <= 2 * u128::from(u64::MAX)),
        "invalid/incomplete positive integer sample blocks"
    );
    let (a, b) = totals(pairs);
    let mean = ratio(a, b) - 1.0;
    // Resampling identical blocks always yields the same integer totals.
    if pairs.windows(2).all(|pair| pair[0] == pair[1]) {
        return Ok([mean; 3]);
    }
    let mut rng = PythonRandom::new(seed);
    let mut distribution = Vec::with_capacity(DRAWS);
    for _ in 0..DRAWS {
        let (mut a, mut b) = (0, 0);
        for _ in 0..BLOCKS {
            let (x, y) = pairs[rng.block()];
            a += x;
            b += y;
        }
        distribution.push(ratio(a, b) - 1.0);
    }
    distribution.sort_by(f64::total_cmp);
    Ok([distribution[LOWER_INDEX], mean, distribution[UPPER_INDEX]])
}

pub fn canonical_interval(raw: [f64; 3], direction: &str) -> Result<[f64; 3]> {
    ensure!(
        raw.iter().all(|x| x.is_finite() && *x > -1.0),
        "invalid ratio interval"
    );
    let [lo, mean, hi] = raw;
    ensure!(lo <= hi, "invalid interval endpoints");
    match direction {
        "forward" => Ok(raw),
        "reverse" => Ok([
            1.0 / (1.0 + hi) - 1.0,
            1.0 / (1.0 + mean) - 1.0,
            1.0 / (1.0 + lo) - 1.0,
        ]),
        _ => anyhow::bail!("invalid direction"),
    }
}

pub fn decision(contrast: &str, interval: [f64; 3]) -> Result<bool> {
    let [lo, _, hi] = canonical_interval(interval, "forward")?;
    match contrast {
        "same_pointer" | "duplicate" => Ok(-0.05 <= lo && lo <= hi && hi <= 0.05),
        "revision" => Ok(lo <= 0.05),
        "near" | "strong" => Ok(lo > 0.05),
        "subthreshold" => Ok(0.0 < lo && lo <= hi && hi <= 0.05),
        _ => anyhow::bail!("invalid contrast"),
    }
}

fn directional_ratio((a, b): Pair, direction: &str) -> f64 {
    if direction == "forward" {
        ratio(a, b) - 1.0
    } else {
        ratio(b, a) - 1.0
    }
}

pub fn describe_cycles(pairs: &[Pair], direction: &str) -> Result<Value> {
    ensure!(
        pairs.len() == BLOCKS && matches!(direction, "forward" | "reverse"),
        "invalid diagnostic cells"
    );
    let values = pairs
        .iter()
        .map(|pair| directional_ratio(*pair, direction))
        .collect::<Vec<_>>();
    let (mean, sd) = mean_and_stdev(&values)?;
    let centered = values.iter().map(|x| x - mean).collect::<Vec<_>>();
    let variance = compensated_sum(centered.iter().map(|x| x * x));
    let lag_one = if variance == 0.0 {
        None
    } else {
        Some(compensated_sum(centered.windows(2).map(|v| v[0] * v[1])) / variance)
    };
    let quarters = pairs
        .as_chunks::<{ BLOCKS / 4 }>()
        .0
        .iter()
        .map(|chunk| directional_ratio(totals(chunk), direction))
        .collect::<Vec<_>>();
    Ok(
        json!({"lag_one_autocorrelation":lag_one,"quarter_ratios":quarters,"cycle_ratio_sample_sd":sd}),
    )
}

fn compensated_sum(values: impl Iterator<Item = f64>) -> f64 {
    // Match the compensated floating sum used by CPython 3.12+.
    let (mut hi, mut lo) = (0.0f64, 0.0f64);
    for x in values {
        let t = hi + x;
        if hi.abs() >= x.abs() {
            lo += (hi - t) + x;
        } else {
            lo += (x - t) + hi;
        }
        hi = t;
    }
    if lo != 0.0 && lo.is_finite() {
        hi + lo
    } else {
        hi
    }
}

fn mean_and_stdev(values: &[f64]) -> Result<(f64, f64)> {
    let mut sum = BigRational::zero();
    let mut squared = BigRational::zero();
    for value in values {
        let exact = BigRational::from_float(*value).context("nonfinite cycle ratio")?;
        squared += &exact * &exact;
        sum += exact;
    }
    let n = BigInt::from(values.len());
    let mean = &sum / &n;
    let variance = (squared - sum * &mean) / (&n - BigInt::from(1));
    Ok((
        mean.to_f64().context("invalid cycle mean")?,
        rounded_sqrt(&variance)?,
    ))
}

fn rounded_sqrt(value: &BigRational) -> Result<f64> {
    let numerator = value.numer().to_biguint().context("negative variance")?;
    let denominator = value
        .denom()
        .to_biguint()
        .context("invalid variance denominator")?;
    if numerator.is_zero() {
        return Ok(0.0);
    }
    // Round to odd at 109 bits before conversion: same correctly rounded
    // square-root-of-fraction algorithm used by Python statistics.stdev.
    let q = (numerator.bits() as i64 - denominator.bits() as i64 - 109).div_euclid(2);
    let (mut n, mut d) = (numerator, denominator);
    if q >= 0 {
        d <<= (2 * q) as usize;
    } else {
        n <<= (-2 * q) as usize;
    }
    let mut root = (&n / &d).sqrt();
    if &root * &root * &d != n {
        root |= BigUint::from(1u8);
    }
    let rounded = if q >= 0 {
        BigRational::from_integer(BigInt::from(root << q as usize))
    } else {
        BigRational::new(
            BigInt::from(root),
            BigInt::from(BigUint::from(1u8) << (-q) as usize),
        )
    };
    rounded.to_f64().context("invalid variance root")
}
