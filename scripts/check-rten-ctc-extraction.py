#!/usr/bin/env python3
"""Check the extraction-only interpreter and exact PyArrow wheel."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

VERSION = (3, 13, 5)
WHEEL = "pyarrow-20.0.0-cp313-cp313-manylinux_2_28_x86_64.whl"
SHA256 = "97c8dc984ed09cb07d618d57d8d4b67a5100a30c3818c2fb0b04599f0da2de7b"


def check_python(name, version):
    if name != "cpython" or tuple(version[:3]) != VERSION:
        raise ValueError("exact CPython 3.13.5 required for Parquet extraction")


def check_wheel(path):
    if path.name != WHEEL:
        raise ValueError("unexpected extraction wheel name")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != SHA256:
        raise ValueError("unexpected extraction wheel SHA256")


class ExtractionTests(unittest.TestCase):
    def test_exact_interpreter(self):
        check_python("cpython", (3, 13, 5, "final", 0))
        for name, version in (("cpython", (3, 14, 0)), ("cpython", (3, 13, 6)),
                              ("pypy", VERSION)):
            with self.assertRaises(ValueError):
                check_python(name, version)

    def test_wheel_rejects_wrong_name_and_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "wrong.whl"
            path.write_bytes(b"wrong artifact")
            with self.assertRaisesRegex(ValueError, "name"):
                check_wheel(path)
            exact_name = path.with_name(WHEEL)
            path.rename(exact_name)
            with self.assertRaisesRegex(ValueError, "SHA256"):
                check_wheel(exact_name)


if __name__ == "__main__":
    mode = sys.argv[1:]
    if mode == ["selftest"]:
        unittest.main(argv=[sys.argv[0]])
    elif mode == ["python"]:
        check_python(sys.implementation.name, sys.version_info)
        print(sys.version)
    elif len(mode) == 2 and mode[0] == "wheel":
        check_wheel(Path(mode[1]))
        print(WHEEL, SHA256)
    else:
        raise SystemExit("expected selftest, python, or wheel PATH")
