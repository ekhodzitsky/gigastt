use super::*;
use gigastt_core::test_support::{load_rnnt_engine, write_rnnt_layout};
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};

#[test]
fn test_poisoned_stream_preserves_binding_errors() -> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    write_rnnt_layout(tmp.path())?;
    let inner = load_rnnt_engine(tmp.path(), 1)?;
    let stream = Stream::new(Arc::new(Engine { inner }))?;
    let failed = catch_unwind(AssertUnwindSafe(|| {
        let _guard = stream.inner.lock();
        resume_unwind(Box::new(()));
    }));
    assert!(failed.is_err() && stream.inner.is_poisoned());
    for result in [stream.process_chunk(vec![0, 0], 16000), stream.flush()] {
        assert!(
            matches!(result, Err(GigasttFfiError::Inference {msg}) if msg == "Stream mutex poisoned")
        );
    }
    Ok(())
}
