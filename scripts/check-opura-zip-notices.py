"""Verify that a binding archive preserves the complete decoder notices."""
import argparse
from pathlib import Path, PurePosixPath
import runpy
import zipfile


verified_payloads = runpy.run_path(Path(__file__).with_name("stage-opura-notices.py"))["verified_payloads"]


def check_archive(path, prefix):
    payloads = verified_payloads()
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        for relative, payload in payloads:
            for name, expected in payload.items():
                member = str(PurePosixPath(prefix) / relative / name)
                if names.count(member) != 1 or archive.read(member) != expected:
                    raise ValueError(f"Missing, duplicate or damaged decoder notice: {member}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--prefix", default="")
    args = parser.parse_args()
    check_archive(args.archive, args.prefix)
