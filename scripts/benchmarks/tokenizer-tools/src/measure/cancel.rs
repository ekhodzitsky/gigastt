//! Convert termination requests into normal errors so overlays are restored.
use anyhow::{Result, ensure};
use nix::sys::signal::{self, SaFlags, SigAction, SigHandler, SigSet, Signal};
use std::sync::atomic::{AtomicBool, Ordering};

static CANCELLED: AtomicBool = AtomicBool::new(false);

extern "C" fn cancel(_: i32) {
    CANCELLED.store(true, Ordering::Relaxed);
}

pub(super) fn install() -> Result<()> {
    let action = SigAction::new(
        SigHandler::Handler(cancel),
        SaFlags::empty(),
        SigSet::empty(),
    );
    // SAFETY: the handler has the required ABI and only stores to a static
    // lock-free atomic flag. All cleanup remains on the normal control path.
    unsafe {
        signal::sigaction(Signal::SIGINT, &action)?;
        signal::sigaction(Signal::SIGTERM, &action)?;
    }
    Ok(())
}

pub(super) fn check() -> Result<()> {
    ensure!(
        !CANCELLED.load(Ordering::Relaxed),
        "tokenizer measurement cancelled"
    );
    Ok(())
}
