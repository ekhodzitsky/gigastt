"""Produce link/build identities from actual independent Cargo release builds."""
import json
from pathlib import Path
import subprocess
import sys

from prepare_fixtures import digest, verify

REVISIONS = {
    "baseline": "648122b47ffc5cb29c142c621b8619bd66174357",
    "candidate": "60358a2fdbc6b8ae9958af18bf227f0ed4b1b6f4",
}
TREES = {
    "baseline": "0a98d6e5dd5451e53258bb4ea030bb9bf4768034",
    "candidate": "a4af8d87dc4fbccfb7e56435f2dff597002786cb",
}
LOCKS = {
    "baseline": "082686628545335df42d8d6d3c2fb689ca4026a5915b6db75bf7058d7bafd61b",
    "candidate": "47433482232d1c63beab90298fcab34a3adf8ce06f61668ccb82344bec8a8826",
}
ORT_SHA = "184360cecb39400bc59f98269ed179f4925bf75dd11be084604f4070edbf1493"


def capture(*args, cwd=None):
    return subprocess.check_output(args, cwd=cwd, text=True).strip()


def attest(root, label):
    source = root / label
    source_rev = capture("git", "rev-parse", "HEAD", cwd=source)
    tree = capture("git", "rev-parse", "HEAD^{tree}", cwd=source)
    if (source_rev, tree) != (REVISIONS[label], TREES[label]):
        raise ValueError("immutable source identity differs")
    if capture("git", "status", "--porcelain", "--untracked-files=all", cwd=source):
        raise ValueError("source checkout changed")
    lock = verify(source / "Cargo.lock", LOCKS[label])
    target = root / f"{label}-target"
    receipts = list(target.glob("release/build/ort-sys-*/output"))
    if len(receipts) != 1:
        raise ValueError("ambiguous ORT link receipt")
    lines = receipts[0].read_text().splitlines()
    if "cargo:rustc-link-lib=static=onnxruntime" not in lines:
        raise ValueError("measured build did not statically link ONNX Runtime")
    archives = {Path(x.removeprefix("cargo:rustc-link-search=native=")) / "libonnxruntime.a"
                for x in lines if x.startswith("cargo:rustc-link-search=native=")}
    archives = {p.resolve() for p in archives if p.is_file()}
    if len(archives) != 1:
        raise ValueError("ambiguous static ORT archive")
    ort = next(iter(archives))
    binary = target / "release/gigastt"
    rustc = capture("rustc", "+1.98.1", "-vV")
    if "release: 1.98.1" not in rustc.splitlines() or "host: x86_64-unknown-linux-gnu" not in rustc.splitlines():
        raise ValueError("toolchain identity differs")
    return {"source_commit": source_rev, "source_tree": tree,
            "cargo_lock_sha256": lock, "binary_sha256": digest(binary),
            "ort_archive_sha256": verify(ort, ORT_SHA), "rustc": rustc,
            "profile": "release", "target": "x86_64-unknown-linux-gnu",
            "features": ["default"] + (["extended-aac"] if label == "candidate" else []),
            "ort_link_receipt_sha256": digest(receipts[0])}, ort


def main():
    root = Path(sys.argv[1]).resolve()
    result = {}
    archives = set()
    for label in REVISIONS:
        result[label], ort = attest(root, label)
        archives.add(ort)
    if len(archives) != 1:
        raise ValueError("arms did not link the same archive")
    if result["baseline"]["rustc"] != result["candidate"]["rustc"]:
        raise ValueError("compiler differs")
    if result["baseline"]["binary_sha256"] == result["candidate"]["binary_sha256"]:
        raise ValueError("binaries unexpectedly identical")
    (root / "build-attestation.json").write_text(json.dumps(result, indent=2) + "\n")
    (root / "ort-path").write_text(str(archives.pop()) + "\n")
    print("Independent release build/link identities verified")


if __name__ == "__main__":
    main()
