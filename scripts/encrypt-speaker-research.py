#!/usr/bin/env python3
"""Seal only bounded research receipts using the established public recipient."""
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tarfile
import tempfile

RECIPIENT_SHA256 = "83c43bbc5e2ad3b1c1441e3a0215eb333e706d00e02aad178d15b4d8bfbc1a53"
AGE_SHA256 = "6626cb0c408c915ed7a0142e07a372407b7026acc851ae9850bdfed17f5707af"
LIMIT = 64 * 1024 * 1024
FILES = ("speaker-performance.log", "speaker-resources-production.log",
         "speaker-resources-legacy-tract.log")
DIRECTORIES = ("target/speaker-ordinary", "target/speaker-revisions",
               "target/speaker-research")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def recipient():
    value = os.environ.get("EVIDENCE_RECIPIENT", "")
    if (not re.fullmatch(r"age1[0-9a-z]{58}", value)
            or hashlib.sha256(value.encode()).hexdigest() != RECIPIENT_SHA256):
        raise ValueError("unexpected research recipient")
    return value


def inventory(root):
    paths = []
    for rel in FILES:
        file = root / rel
        if file.exists() or file.is_symlink():
            paths.append(file)
    for rel in DIRECTORIES:
        directory = root / rel
        if not directory.exists() and not directory.is_symlink():
            continue
        if directory.resolve(strict=True) != directory or not directory.is_dir():
            raise ValueError("unexpected evidence directory")
        for file in directory.rglob("*"):
            if file.is_symlink():
                raise ValueError("symlink in research evidence")
            if not file.is_dir():
                paths.append(file)
    if len(paths) > 128:
        raise ValueError("too many research evidence files")
    records = []
    total = 0
    for file in sorted(paths):
        status = file.lstat()
        if (file.resolve(strict=True) != file or not stat.S_ISREG(status.st_mode)
                or status.st_nlink != 1 or file.suffix not in (".json", ".jsonl", ".log")):
            raise ValueError("unexpected research evidence file")
        total += status.st_size
        if total > LIMIT:
            raise ValueError("research evidence size limit exceeded")
        records.append({"path": str(file.relative_to(root)), "size": status.st_size,
                        "sha256": digest(file)})
    if not records:
        raise ValueError("no research evidence to encrypt")
    return records


def archive(root, output, records):
    def member(name, size):
        info = tarfile.TarInfo(name)
        info.size, info.mode = size, 0o600
        return info
    with tarfile.open(output, "w:gz") as sealed:
        for record in records:
            file = root / record["path"]
            with file.open("rb") as stream:
                sealed.addfile(member(record["path"], record["size"]), stream)
        manifest = (json.dumps(records, indent=2) + "\n").encode()
        sealed.addfile(member("evidence-manifest.json", len(manifest)), io.BytesIO(manifest))
    if inventory(root) != records:
        raise ValueError("research evidence changed during packaging")


def encrypt(root, destination, age):
    os.umask(0o077)
    root = root.resolve(strict=True)
    value = recipient()
    if digest(age) != AGE_SHA256:
        raise ValueError("unexpected encryption executable")
    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    records = inventory(root)
    output = destination / "speaker-evidence.tar.gz.age"
    with tempfile.TemporaryDirectory(prefix="speaker-plaintext-", dir=destination) as tmp:
        plain = Path(tmp) / "evidence.tar.gz"
        archive(root, plain, records)
        subprocess.run([str(age), "-r", value, "-o", str(output), str(plain)],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       check=True, timeout=90)
        if not 0 < output.stat().st_size <= LIMIT:
            raise ValueError("encrypted research evidence exceeded size limit")
    return digest(output)


def main():
    try:
        if sys.argv[1:] == ["--check-recipient"]:
            recipient()
            print("research recipient verified")
            return
        if len(sys.argv) != 4:
            raise ValueError("expected root, destination and pinned age executable")
        fingerprint = encrypt(*(Path(arg) for arg in sys.argv[1:]))
        print(f"encrypted speaker evidence sha256={fingerprint}")
    except Exception:
        # No raw measurements, recipient contents or private paths in job logs.
        raise SystemExit("research evidence encryption failed; no raw upload")


if __name__ == "__main__":
    main()
