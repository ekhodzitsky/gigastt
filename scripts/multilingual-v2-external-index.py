#!/usr/bin/env python3
"""Print the canonical exact Multilingual-v2 encoder external-data inventory."""
import argparse
import hashlib
import json
import re
import stat
import sys
from pathlib import Path

EXPECTED_COUNT = 501
EXPECTED_BYTES = 3091081728
EXPECTED_SHA256 = "ce090f6ebd654dfe4108c6bf196b6bb80f3fc44994d217381119e1e9757566b6"
NAME = re.compile(r"multilingual_v2_rnnt_encoder_[A-Za-z0-9_.-]+")


STREAM_COUNT = 532
STREAM_BYTES = 3082549248
STREAM_SHA256 = "ffe9d78fa59c6334719e7581ed6bf4bee2d0c567b3ab72ef23a48723c6a75a3c"
STREAM_NAME = re.compile(r"multilingual_v2_rnnt_dynamic_stream_step_[A-Za-z0-9_.-]+")


def inventory(directory, streaming=False):
    count, total, digest, name = (
        (STREAM_COUNT, STREAM_BYTES, STREAM_SHA256, STREAM_NAME)
        if streaming else (EXPECTED_COUNT, EXPECTED_BYTES, EXPECTED_SHA256, NAME)
    )
    files = sorted(p for p in directory.iterdir() if name.fullmatch(p.name))
    if len(files) != count:
        raise ValueError(f"expected {count} qualified initializer files")
    sizes = {}
    for path in files:
        meta = path.lstat()
        if not stat.S_ISREG(meta.st_mode) or meta.st_size < 1:
            raise ValueError(f"initializer is not a nonempty regular file: {path.name}")
        sizes[path.name] = meta.st_size
    if sum(sizes.values()) != total:
        raise ValueError("initializer total size is not qualified")
    entries = {}
    for path in files:
        with path.open("rb") as raw:
            file_digest = hashlib.file_digest(raw, "sha256").hexdigest()
        entries[path.name] = {"bytes": sizes[path.name], "sha256": file_digest}
    encoded = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("ascii")
    if streaming:
        # The separately qualified streaming inventory includes a terminal LF.
        encoded += b"\n"
    if hashlib.sha256(encoded).hexdigest() != digest:
        raise ValueError("initializer inventory does not match the qualified export")
    return encoded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export_directory", type=Path)
    parser.add_argument("--streaming", action="store_true", help="exact conditioned streaming step inventory, not the full-context encoder")
    args = parser.parse_args()
    try:
        sys.stdout.buffer.write(inventory(args.export_directory, args.streaming))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
