//! Run isolated revision builds concurrently, never the timed measurements.
use crate::{ROLES, cancel};
use anyhow::{Context, Result, anyhow, bail};
use std::thread;

/// Join both workers before returning, even on failure. Index 0 is the base,
/// index 1 is the candidate. Keep shared report writes outside the callback.
pub fn parallel<T: Send>(build: impl Fn(usize) -> Result<T> + Sync) -> Result<[T; 2]> {
    cancel::check()?;
    let build = &build;
    let [base, candidate] = thread::scope(|scope| {
        let workers = [0, 1].map(|index| {
            thread::Builder::new()
                .name(ROLES[index].to_owned())
                .spawn_scoped(scope, move || build(index))
        });
        workers.map(|worker| {
            worker
                .context("start build worker")?
                .join()
                .map_err(|_| anyhow!("build worker panicked"))?
        })
    });
    match (base, candidate) {
        (Err(left), Err(right)) => bail!("base build: {left:#}, candidate build: {right:#}"),
        (Err(error), _) => Err(error).context("base build"),
        (_, Err(error)) => Err(error).context("candidate build"),
        (Ok(left), Ok(right)) => {
            cancel::check()?;
            Ok([left, right])
        }
    }
}
