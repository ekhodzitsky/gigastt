"""Verify that a binding archive preserves the complete Opura notices."""
import argparse
from pathlib import Path, PurePosixPath
import runpy
import zipfile


verified_payload = runpy.run_path(Path(__file__).with_name("stage-opura-notices.py"))["verified_payload"]


def check_archive(path, prefix):
    relative, payload = verified_payload()
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        for name, expected in payload.items():
            member = str(PurePosixPath(prefix) / relative / name)
            if names.count(member) != 1 or archive.read(member) != expected:
                raise ValueError(f"Missing, duplicate or damaged Opura notice: {member}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--prefix", default="")
    args = parser.parse_args()
    check_archive(args.archive, args.prefix)
