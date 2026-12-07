"""Verify and stage the pinned Opura, Syom and Unlace notices for redistribution."""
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


SYOM_VERSION = "0.10.3"
SYOM_PACKAGE_SHA256 = "38d60edf8102a376deb2c2d673dafdb5ca0d40a7ffe7ae38958da9ffba3e6d40"
SYOM_NOTICES = {
    "LICENSE": "a708941648b86e87f6952dd0c3c95d68cfdb3eded139b6e7ac2a3fc822a815c4",
    "NOTICE": "805cbd0fec63300eae0ae840b9b2d901b864582d78365b69579a469c406982aa",
}

UNLACE_VERSION = "0.2.5"
UNLACE_PACKAGE_SHA256 = "95fc2300ef6cc68a2353b4d34ad1965c5445360e4eac5c9c6db34bca9eaf226b"
UNLACE_NOTICES = {
    "LICENSE": "6fe69a291ac51ce0bd3e3db5bdac713a2546071508a7ee6eb012397c83587f3a",
}


def verified_payload(entries, package, version, package_sha256, notices):
    # Cargo writes one field per line in each generated lockfile entry.
    matches = [entry for entry in entries if f'name = "{package}"' in entry]
    expected = {f'version = "{version}"', f'checksum = "{package_sha256}"'}
    if len(matches) != 1 or not expected.issubset(matches[0]):
        raise ValueError(f"{package.title()} package pin differs from the verified notices")

    relative = Path("notices") / f"{package}-{version}"
    payload = {}
    for name, expected in notices.items():
        data = (ROOT / "packaging" / relative / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"{package.title()} notice checksum mismatch for {name}")
        payload[name] = data

    return relative, payload


def verified_payloads():
    entries = [set(entry.splitlines()) for entry in
               (ROOT / "Cargo.lock").read_text(encoding="utf-8").split("[[package]]")]
    payloads = [verified_payload(entries, "opura", VERSION, PACKAGE_SHA256, NOTICES)]
    # Historical Opura-only source checkouts remain valid.
    if any('name = "syom"' in entry for entry in entries):
        payloads.append(verified_payload(entries, "syom", SYOM_VERSION, SYOM_PACKAGE_SHA256, SYOM_NOTICES))
    if any('name = "unlace"' in entry for entry in entries):
        payloads.append(verified_payload(entries, "unlace", UNLACE_VERSION, UNLACE_PACKAGE_SHA256, UNLACE_NOTICES))
    return payloads


def stage(destination):
    for relative, payload in verified_payloads():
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
        verified_payloads()
    elif args.stage is not None and not args.verify_only:
        stage(args.stage)
    else:
        parser.error("specify a staging directory or --verify-only")
