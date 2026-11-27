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


def inventory(directory):
    files = sorted(p for p in directory.iterdir() if NAME.fullmatch(p.name))
    if len(files) != EXPECTED_COUNT:
        raise ValueError(f"expected {EXPECTED_COUNT} qualified initializer files")
    sizes = {}
    for path in files:
        meta = path.lstat()
        if not stat.S_ISREG(meta.st_mode) or meta.st_size < 1:
            raise ValueError(f"initializer is not a nonempty regular file: {path.name}")
        sizes[path.name] = meta.st_size
    if sum(sizes.values()) != EXPECTED_BYTES:
        raise ValueError("initializer total size is not qualified")
    entries = {}
    for path in files:
        with path.open("rb") as raw:
            digest = hashlib.file_digest(raw, "sha256").hexdigest()
        entries[path.name] = {"bytes": sizes[path.name], "sha256": digest}
    encoded = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("ascii")
    if hashlib.sha256(encoded).hexdigest() != EXPECTED_SHA256:
        raise ValueError("initializer inventory does not match the qualified export")
    return encoded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export_directory", type=Path)
    args = parser.parse_args()
    try:
        sys.stdout.buffer.write(inventory(args.export_directory))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
