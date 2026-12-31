//! C layout and success conditions for the pinned DFTI bridge.
use anyhow::{Result, ensure};
#[repr(C)]
#[derive(Debug, Default)]
pub(super) struct MklStatus {
    native_status: i64,
    cleanup_status: i64,
    stage: i32,
    prior_threads: i32,
    effective_threads: i32,
    restored_previous: i32,
    descriptor_released: i32,
}

impl MklStatus {
    pub(super) fn check(&self, code: i32) -> Result<()> {
        ensure!(
            code == 0
                && self.stage == 0
                && self.native_status == 0
                && self.cleanup_status == 0
                && self.prior_threads >= 0
                && self.effective_threads == 1
                && self.restored_previous == 1
                && self.descriptor_released == 1,
            "MKL DFTI failed: {self:?}"
        );
        Ok(())
    }
}
