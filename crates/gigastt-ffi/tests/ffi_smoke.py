#!/usr/bin/env python3
"""Smoke tests for the gigastt C-ABI FFI layer.

Run after building the shared library:
    cargo build -p gigastt-ffi
    python crates/gigastt-ffi/tests/ffi_smoke.py

Expects the library at:
    target/debug/libgigastt_ffi.{so,dylib}   (or release/ if CARGO_PROFILE=release)
"""

import ctypes
import json
import os
import platform
import sys
import tempfile
from pathlib import Path


def find_library() -> Path:
    """Locate libgigastt shared library relative to project root."""
    profile = os.environ.get("CARGO_PROFILE", "debug")
    root = Path(__file__).parent.parent.parent.parent
    target_dir = Path(os.environ.get("CARGO_TARGET_DIR", root / "target")) / profile

    system = platform.system()
    if system == "Darwin":
        name = "libgigastt_ffi.dylib"
    elif system == "Linux":
        name = "libgigastt_ffi.so"
    elif system == "Windows":
        name = "gigastt_ffi.dll"
    else:
        raise RuntimeError(f"Unsupported platform: {system}")

    candidate = target_dir / name
    if not candidate.exists():
        raise FileNotFoundError(
            f"Shared library not found: {candidate}\n"
            f"Build it first: cargo build -p gigastt-ffi"
        )
    return candidate


def load_lib() -> ctypes.CDLL:
    lib_path = find_library()
    # On macOS, help the dynamic linker find transitive deps (ort, etc.)
    if platform.system() == "Darwin":
        os.environ.setdefault("DYLD_LIBRARY_PATH", str(lib_path.parent))
    return ctypes.CDLL(str(lib_path))


def test_engine_new_null():
    lib = load_lib()
    lib.gigastt_engine_new.restype = ctypes.c_void_p
    result = lib.gigastt_engine_new(None)
    assert not result, f"expected NULL for null model_dir, got {result}"
    print("✓ gigastt_engine_new(NULL) -> NULL")


def test_engine_new_nonexistent():
    lib = load_lib()
    lib.gigastt_engine_new.restype = ctypes.c_void_p
    result = lib.gigastt_engine_new(b"/nonexistent/path/models")
    assert not result, f"expected NULL for missing models, got {result}"
    print("✓ gigastt_engine_new('/nonexistent') -> NULL")


def test_string_free_null():
    lib = load_lib()
    # Should be a no-op, not a crash.
    lib.gigastt_string_free(None)
    print("✓ gigastt_string_free(NULL) -> no crash")


def test_stream_process_chunk_null():
    lib = load_lib()
    lib.gigastt_stream_process_chunk.restype = ctypes.c_void_p
    result = lib.gigastt_stream_process_chunk(
        None,  # engine
        None,  # stream
        None,  # pcm16_bytes
        0,     # len
        16000, # sample_rate
    )
    assert not result, f"expected NULL for null args, got {result}"
    print("✓ gigastt_stream_process_chunk(null...) -> NULL")


def test_stream_flush_null():
    lib = load_lib()
    lib.gigastt_stream_flush.restype = ctypes.c_void_p
    result = lib.gigastt_stream_flush(None, None)
    assert not result, f"expected NULL for null args, got {result}"
    print("✓ gigastt_stream_flush(null, null) -> NULL")


class V4EngineResult(ctypes.Structure):
    _fields_ = [("engine", ctypes.c_void_p), ("error", ctypes.c_void_p)]


def test_v4_file_profiles():
    lib = load_lib()
    lib.gigastt_v4_supported.argtypes = []
    lib.gigastt_v4_supported.restype = ctypes.c_bool
    supported = lib.gigastt_v4_supported()
    lib.gigastt_string_free.argtypes = [ctypes.c_void_p]
    lib.gigastt_string_free.restype = None

    rnnt = lib.gigastt_v4_engine_new
    ctc = lib.gigastt_v4_ctc_engine_new
    multilingual = lib.gigastt_v4_multilingual_v2_engine_new
    for constructor in (rnnt, ctc, multilingual):
        constructor.restype = V4EngineResult
        constructor.argtypes = [ctypes.c_char_p] * (4 if constructor is multilingual else 3)

    def expect_error(result, code):
        assert not result.engine and result.error, (result.engine, result.error)
        try:
            error = json.loads(ctypes.string_at(result.error))["error"]
            assert error["code"] == (code if supported else "unsupported_capability"), error
        finally:
            lib.gigastt_string_free(result.error)

    with tempfile.TemporaryDirectory() as empty:
        path = os.fsencode(empty)
        for constructor in (rnnt, ctc):
            for style in (b"raw", b"e2e"):
                expect_error(constructor(path, path, style), "model_load_error")
            expect_error(constructor(path, path, b"unknown"), "invalid_input")
        for style in (b"raw", b"e2e"):
            for hint in (None, b"auto", b"KZ", b"ru-en"):
                expect_error(multilingual(path, path, style, hint), "model_load_error")
        for hint in (b"", b"unknown", b"\xff"):
            expect_error(multilingual(path, path, b"raw", hint), "invalid_language_hint")

    print(f"✓ v4 file constructor error ownership and explicit profiles (supported={supported})")


def main():
    print("gigastt FFI smoke tests")
    print("-" * 40)
    test_engine_new_null()
    test_engine_new_nonexistent()
    test_string_free_null()
    test_stream_process_chunk_null()
    test_stream_flush_null()
    test_v4_file_profiles()
    print("-" * 40)
    print("All FFI smoke tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
