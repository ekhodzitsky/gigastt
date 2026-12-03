"""Exercise the generated Python file API against its matching native library."""

import sys
import tempfile

import gigastt_uniffi as g


def expect_error(error_type, load, *args):
    try:
        load(*args)
    except error_type as error:
        return error
    raise AssertionError(f"expected {error_type.__name__}")


def main():
    supported = "--v4-mkl" in sys.argv
    assert g.v4_supported() == supported
    assert callable(g.V4Engine.transcribe_file)
    assert callable(g.V4Engine.load_ctc)
    assert callable(g.V4Engine.load_multilingual_v2)

    errors = g.V4BindingError
    unavailable = errors.UnsupportedCapability
    with tempfile.TemporaryDirectory() as empty_pack:
        loaders = (g.V4Engine, g.V4Engine.load_ctc, g.V4Engine.load_multilingual_v2)
        for load in loaders:
            expect_error(
                errors.InvalidArgument if supported else unavailable,
                load, empty_pack, empty_pack, "auto",
            )
            for style in ("raw", "e2e"):
                expect_error(
                    errors.ModelNotFound if supported else unavailable,
                    load, empty_pack, empty_pack, style,
                )

        load = g.V4Engine.load_multilingual_v2
        for hint in ("", "xx", "ru,kk"):
            error = expect_error(
                errors.InvalidArgument if supported else unavailable,
                load, empty_pack, empty_pack, "e2e", hint,
            )
            if supported:
                assert "language hint" in str(error)
        for hint in (None, "auto", "KZ", "ru-en"):
            expect_error(
                errors.ModelNotFound if supported else unavailable,
                load, empty_pack, empty_pack, "e2e", hint,
            )


if __name__ == "__main__":
    main()
