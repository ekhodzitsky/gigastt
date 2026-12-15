//! Reserve a session without incrementing the counter beyond its limit.
use super::{AtomicUsize, GigasttError, Ordering, V4_STREAM_MAX_SESSIONS};

// AtomicUsize::try_update is not available on the minimum Rust version.
pub(super) fn reserve(active: &AtomicUsize) -> Result<(), GigasttError> {
    let mut count = active.load(Ordering::Acquire);
    while count < V4_STREAM_MAX_SESSIONS {
        match active.compare_exchange(count, count + 1, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return Ok(()),
            Err(current) => count = current,
        }
    }
    Err(GigasttError::InvalidInput {
        message: "v4 streaming session limit reached".into(),
    })
}

#[cfg(test)]
mod tests;
