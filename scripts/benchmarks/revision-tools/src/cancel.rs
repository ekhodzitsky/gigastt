//! Convert interruption to normal errors so disposable worktrees are removed.
use anyhow::{Result, ensure};
use std::sync::atomic::{AtomicBool, Ordering};

static CANCELLED: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn cancelled(_: i32) {
    CANCELLED.store(true, Ordering::Relaxed);
}

#[cfg(unix)]
pub fn install() -> Result<()> {
    use nix::sys::signal::{self, SaFlags, SigAction, SigHandler, SigSet, Signal};
    let action = SigAction::new(
        SigHandler::Handler(cancelled),
        SaFlags::empty(),
        SigSet::empty(),
    );
    // SAFETY: handler has the required ABI and only stores to a static
    // lock-free atomic flag. All cleanup runs on the normal control path.
    unsafe {
        signal::sigaction(Signal::SIGINT, &action)?;
        signal::sigaction(Signal::SIGTERM, &action)?;
    }
    Ok(())
}

#[cfg(not(unix))]
pub fn install() -> Result<()> {
    Ok(())
}

pub fn check() -> Result<()> {
    ensure!(
        !CANCELLED.load(Ordering::Relaxed),
        "revision comparison cancelled"
    );
    Ok(())
}
