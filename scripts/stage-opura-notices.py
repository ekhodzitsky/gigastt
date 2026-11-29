"""Verify and stage the published Opura notices for binary redistribution."""
import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = "0.2.14"
PACKAGE_SHA256 = "06d03801685d383d92351626f5fa7349547776be1c6ac29a63741a9e60a4fe4c"
NOTICES = {
    "LICENSE": "36a17a657e71cac2a86e46bea3957b3a3fac4ada2e3c918de4d2253b2b52db12",
    "THIRD_PARTY_NOTICES.md": "7e382e1c7dcc128a693f4b5fb9d82b93828864f05d29fb5db548b5edb2457e57",
}


def verified_payload():
    # Cargo writes one field per line in each generated lockfile entry.
    entries = (ROOT / "Cargo.lock").read_text(encoding="utf-8").split("[[package]]")
    opura = [set(entry.splitlines()) for entry in entries if 'name = "opura"' in entry.splitlines()]
    expected = {f'version = "{VERSION}"', f'checksum = "{PACKAGE_SHA256}"'}
    if len(opura) != 1 or not expected.issubset(opura[0]):
        raise ValueError("Opura package pin differs from the verified notices")

    relative = Path("notices") / f"opura-{VERSION}"
    payload = {}
    for name, expected in NOTICES.items():
        data = (ROOT / "packaging" / relative / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Opura notice checksum mismatch for {name}")
        payload[name] = data

    return relative, payload


def stage(destination):
    relative, payload = verified_payload()
    target = destination / relative
    target.mkdir(parents=True, exist_ok=True)
    for name, data in payload.items():
        (target / name).write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path, nargs="?")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only and args.stage is None:
        verified_payload()
    elif args.stage is not None and not args.verify_only:
        stage(args.stage)
    else:
        parser.error("specify a staging directory or --verify-only")
