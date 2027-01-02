use std::ffi::{CStr, CString, c_char};
use std::ptr;

use super::boundary::{catch_ffi_panic, to_cstring};
use super::*;

mod stream;

#[test]
fn test_catch_ffi_panic_swallows_unwind() {
    assert!(catch_ffi_panic("test", || -> i32 { panic!("boom") }).is_none());
    assert_eq!(catch_ffi_panic("test", || 7), Some(7));
}

fn shared_test_engine() -> *mut GigasttEngine {
    use std::sync::OnceLock;
    // The C handle encodes a table key. No thread dereferences the pointer.
    static ENGINE: OnceLock<usize> = OnceLock::new();
    let id = ENGINE.get_or_init(|| {
        let dir = CString::new(gigastt_core::model::default_model_dir()).unwrap();
        // SAFETY: dir is a live NUL-terminated string for the entire call.
        let engine = unsafe { gigastt_engine_new(dir.as_ptr()) };
        assert!(!engine.is_null(), "failed to load engine for ffi tests");
        engine.addr()
    });
    ptr::without_provenance_mut(*id)
}

fn generate_test_wav(duration_s: u32, sample_rate: u32) -> Vec<u8> {
    let num_samples = sample_rate * duration_s;
    let data_size = num_samples * 2;
    let file_size = 44 + data_size;
    let mut wav = Vec::with_capacity(file_size as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(file_size - 8).to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_size.to_le_bytes());
    for i in 0..num_samples {
        let sample =
            (440.0_f64 * 2.0 * std::f64::consts::PI * i as f64 / sample_rate as f64).sin() * 1000.0;
        wav.extend_from_slice(&(sample as i16).to_le_bytes());
    }
    wav
}

fn quantize(dir: Option<&CStr>, force: bool) -> Result<String, std::ffi::IntoStringError> {
    let path = dir.map_or(ptr::null(), CStr::as_ptr);
    // SAFETY: the ABI accepts null, and any borrowed C string outlives the call.
    let r = unsafe { gigastt_quantize_model(path, force) };
    assert!(!r.is_null());
    // SAFETY: copy the owned, terminated result before releasing it once via the ABI.
    let message = unsafe { CStr::from_ptr(r) }.to_owned();
    unsafe { gigastt_string_free(r) };
    message.into_string()
}

#[test]
fn test_quantize_model_null_dir() -> Result<(), std::ffi::IntoStringError> {
    assert!(quantize(None, false)?.contains("null"));
    Ok(())
}

#[test]
fn test_quantize_model_invalid_utf8() -> Result<(), std::ffi::IntoStringError> {
    assert!(quantize(Some(c"\x80\x81\x82"), false)?.contains("UTF-8"));
    Ok(())
}

#[test]
fn test_engine_new_null() {
    let engine = unsafe { gigastt_engine_new(ptr::null()) };
    assert!(engine.is_null());
}

#[test]
fn test_engine_new_invalid_utf8() {
    let bad = [0x80u8, 0x81, 0x82, 0];
    let engine = unsafe { gigastt_engine_new(bad.as_ptr() as *const c_char) };
    assert!(engine.is_null());
}

#[test]
fn test_engine_free_null() {
    unsafe { gigastt_engine_free(ptr::null_mut()) };
}

#[test]
fn test_transcribe_file_null_engine() {
    let file = CString::new("audio.wav").unwrap();
    let r = unsafe { gigastt_transcribe_file(ptr::null_mut(), file.as_ptr()) };
    assert!(r.is_null());
}

#[test]
fn test_transcribe_file_null_file() {
    let r = unsafe { gigastt_transcribe_file(ptr::null_mut(), ptr::null()) };
    assert!(r.is_null());
}

#[test]
fn test_to_cstring_valid() {
    let c = to_cstring("hello");
    assert_eq!(c.to_str().unwrap(), "hello");
}

#[test]
fn test_to_cstring_with_nul_fallback() {
    let c = to_cstring("hel\0lo");
    assert_eq!(c.to_str().unwrap(), "invalid string");
}

#[test]
#[ignore = "requires model"]
fn test_transcribe_file_absolute_path_rejected() {
    let engine = shared_test_engine();
    let file = CString::new("/etc/passwd").unwrap();
    let r = unsafe { gigastt_transcribe_file(engine, file.as_ptr()) };
    assert!(r.is_null());
}

#[test]
#[ignore = "requires model"]
fn test_transcribe_file_parent_dir_rejected() {
    let engine = shared_test_engine();
    let file = CString::new("../secret.wav").unwrap();
    let r = unsafe { gigastt_transcribe_file(engine, file.as_ptr()) };
    assert!(r.is_null());
}

#[test]
#[ignore = "requires model"]
fn test_transcribe_file_success() {
    let engine = shared_test_engine();
    let wav = generate_test_wav(1, 16000);
    let path = std::path::Path::new("target").join("tmp_ffi_test.wav");
    std::fs::create_dir_all("target").unwrap();
    std::fs::write(&path, &wav).unwrap();
    let c_path = CString::new(path.to_str().unwrap()).unwrap();
    let r = unsafe { gigastt_transcribe_file(engine, c_path.as_ptr()) };
    assert!(!r.is_null(), "transcribe_file returned null");
    let s = unsafe { CStr::from_ptr(r) }.to_str().unwrap();
    // A sine wave is not speech; result may be empty.  Just verify it's valid UTF-8.
    let _ = s;
    unsafe { gigastt_string_free(r) };
    let _ = std::fs::remove_file(&path);
}

#[test]
#[ignore = "requires model"]
fn test_engine_new_with_pool_size_success() {
    let dir = CString::new(gigastt_core::model::default_model_dir()).unwrap();
    let engine = unsafe { gigastt_engine_new_with_pool_size(dir.as_ptr(), 1) };
    assert!(!engine.is_null());
    unsafe { gigastt_engine_free(engine) };
}

#[test]
#[ignore = "requires model"]
fn test_quantize_model_idempotent() -> Result<(), Box<dyn std::error::Error>> {
    let dir = CString::new(gigastt_core::model::default_model_dir())?;
    assert_eq!(quantize(Some(&dir), false)?, "ok");
    Ok(())
}

#[test]
fn test_ffi_quantize_refuses_versioned_pack_with_legacy_files()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let variant = gigastt_core::model::ModelVariant::Rnnt;
    let encoder = tmp.path().join(variant.encoder_file());
    let int8 = tmp.path().join(variant.encoder_int8_file());
    std::fs::write(encoder, b"legacy")?;
    std::fs::write(&int8, b"original int8")?;
    std::fs::write(
        tmp.path().join(gigastt_core::model::MANIFEST_FILE),
        "schema_version = 1\nfamily = \"gigaam_v4\"\n",
    )?;
    let dir = CString::new(tmp.path().as_os_str().as_encoded_bytes())?;
    let message = quantize(Some(&dir), false)?;
    assert!(message.contains("versioned model packs"), "{message}");
    assert_eq!(std::fs::read(int8)?, b"original int8");
    Ok(())
}

#[test]
fn test_string_free_null() {
    unsafe { gigastt_string_free(ptr::null_mut()) };
}

/// An empty directory holds no encoder, so `Engine::load_*` returns Err and
/// the FFI wrapper must surface that as a NULL handle (engine-load error
/// branch), without needing the real model on disk.
#[test]
fn test_engine_new_with_pool_size_missing_model_returns_null() {
    let tmp = std::env::temp_dir().join(format!("gigastt_ffi_empty_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let dir = CString::new(tmp.to_str().unwrap()).unwrap();
    let engine = unsafe { gigastt_engine_new_with_pool_size(dir.as_ptr(), 1) };
    assert!(engine.is_null());
    let _ = std::fs::remove_dir_all(&tmp);
}

/// The default-pool wrapper funnels through the same load path, so a
/// model-less directory must likewise yield a NULL handle.
#[test]
fn test_engine_new_missing_model_returns_null() {
    let tmp =
        std::env::temp_dir().join(format!("gigastt_ffi_empty_default_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let dir = CString::new(tmp.to_str().unwrap()).unwrap();
    let engine = unsafe { gigastt_engine_new(dir.as_ptr()) };
    assert!(engine.is_null());
    let _ = std::fs::remove_dir_all(&tmp);
}

fn check_missing_encoder(force: bool) -> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let dir = CString::new(tmp.path().as_os_str().as_encoded_bytes())?;
    let message = quantize(Some(&dir), force)?;
    assert!(
        message.contains("no recognition-head encoder"),
        "unexpected message: {message}"
    );
    Ok(())
}

#[test]
fn test_quantize_model_no_encoder_found() -> Result<(), Box<dyn std::error::Error>> {
    check_missing_encoder(false)
}

#[test]
fn test_quantize_model_no_encoder_found_forced() -> Result<(), Box<dyn std::error::Error>> {
    check_missing_encoder(true)
}

/// Invalid UTF-8 in `model_dir` must yield a NULL engine handle via the
/// pool-size wrapper's UTF-8 guard.
#[test]
fn test_engine_new_with_pool_size_invalid_utf8() {
    let bad = [0x80u8, 0x81, 0x82, 0];
    let engine = unsafe { gigastt_engine_new_with_pool_size(bad.as_ptr() as *const c_char, 1) };
    assert!(engine.is_null());
}

/// Transcribing with a freed engine must be rejected by the early
/// `disposed` check, returning NULL. Loading a real engine is required to
/// build a disposable handle, so this is model-gated.
#[test]
#[ignore = "requires model"]
fn test_transcribe_file_disposed_engine_returns_null() {
    let dir = CString::new(gigastt_core::model::default_model_dir()).unwrap();
    let engine = unsafe { gigastt_engine_new_with_pool_size(dir.as_ptr(), 1) };
    assert!(!engine.is_null());
    unsafe { gigastt_engine_free(engine) };
    let file = CString::new("audio.wav").unwrap();
    let r = unsafe { gigastt_transcribe_file(engine, file.as_ptr()) };
    assert!(r.is_null());
}

#[test]
fn test_engine_new_with_threads_null() {
    let engine = unsafe { gigastt_engine_new_with_threads(ptr::null(), 1, 4) };
    assert!(engine.is_null());
}

#[test]
fn test_engine_new_with_threads_invalid_utf8() {
    let bad = [0x80u8, 0x81, 0x82, 0];
    let engine = unsafe { gigastt_engine_new_with_threads(bad.as_ptr() as *const c_char, 1, 4) };
    assert!(engine.is_null());
}

/// A model-less directory must yield a NULL handle for any thread count,
/// including the out-of-range values 0 and a very large one (both clamped).
#[test]
fn test_engine_new_with_threads_missing_model_returns_null() {
    let tmp = std::env::temp_dir().join(format!("gigastt_ffi_threads_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let dir = CString::new(tmp.to_str().unwrap()).unwrap();
    for threads in [0usize, 1, 4, usize::MAX] {
        let engine = unsafe { gigastt_engine_new_with_threads(dir.as_ptr(), 1, threads) };
        assert!(engine.is_null(), "threads = {threads}");
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
#[ignore = "requires model"]
fn test_engine_new_with_threads_success() {
    let dir = CString::new(gigastt_core::model::default_model_dir()).unwrap();
    for threads in [1usize, 2] {
        let engine = unsafe { gigastt_engine_new_with_threads(dir.as_ptr(), 1, threads) };
        assert!(!engine.is_null(), "threads = {threads}");
        unsafe { gigastt_engine_free(engine) };
    }
}

#[test]
fn test_panic_diagnostic_tolerates_a_closed_sink() {
    super::boundary::write_panic(&mut [][..], "closed");
    let mut log = Vec::new();
    super::boundary::write_panic(&mut log, "open");
    assert_eq!(log, b"open: panic\n");
}
