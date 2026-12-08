"""One-source ASR test-target qualification helpers (research only)."""
import hashlib
import math
import json
import re
import os
from pathlib import Path
import subprocess

SOURCE = "94b4f84babab43c67d45f2fdc6276ce398e95e44"
TREE = "5bbaadbcf6d048ece9a06a3aab5fadde92d9b676"
PROBE_SHA = "e6493d2da92298b0f8f4aa44bf5b4a04f44f135636eb18dce308bf6f1d6f69c1"
ROLE_FEATURES = ["async-pool", "default", "diarization", "file-decode", "net", "quantize"]
PROFILE = {"opt_level": "3", "debuginfo": 0, "debug_assertions": False,
           "overflow_checks": False, "test": True}
INNER = Path("crates/gigastt-core/src/inference/engine/asr_revision_probe.rs")
MODULE = INNER.with_name("mod.rs")
OUTER = Path("crates/gigastt-core/tests/asr_revision_probe.rs")
DECLARATION = (b'\n#[cfg(all(test, target_os = "linux", feature = "file-decode"))]\n'
               b'mod asr_revision_probe;\n')
HEADER = b"""use gigastt_core::{inference::Engine, model::ModelVariant};
use std::path::PathBuf;
mod runtime {
    pub use gigastt_core::ExecutionProviderChoice;
}
"""
FILTERS = {
    "base": "inference::engine::asr_revision_probe::test_asr_revision_probe",
    "candidate": "test_asr_revision_probe",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def external_probe(harness):
    """Replace only the exact private wildcard import, not the test body."""
    if digest(harness) != PROBE_SHA or harness.count(b"use super::*;\n") != 1:
        raise ValueError("unreviewed ASR harness")
    return harness.replace(b"use super::*;\n", HEADER, 1)


def git(tree, *args):
    return subprocess.check_output(["git", "-C", str(tree), *args])


def role_overlay(tree, side, harness):
    """Create only the predeclared role-specific overlay in a clean exact source."""
    if side not in FILTERS:
        raise ValueError("unknown ASR qualification role")
    tree = tree.resolve(strict=True)
    if (git(tree, "rev-parse", "HEAD").decode().strip() != SOURCE
            or git(tree, "rev-parse", "HEAD^{tree}").decode().strip() != TREE
            or git(tree, "status", "--porcelain", "--untracked-files=all")):
        raise ValueError("unexpected ASR qualification source")
    # Verify the original harness for both roles before writing anything.
    external = external_probe(harness)
    path = INNER if side == "base" else OUTER
    data = harness if side == "base" else external
    target = tree / path
    if target.parent.resolve() != target.parent or not target.parent.is_dir():
        raise ValueError("unexpected probe parent path")
    if side == "base":
        module = tree / MODULE
        original = git(tree, "show", f"HEAD:{MODULE.as_posix()}")
        if module.is_symlink() or module.read_bytes() != original:
            raise ValueError("engine module differs from immutable source")
    with target.open("xb") as stream:
        stream.write(data)
    if side == "base":
        with module.open("ab") as stream:
            stream.write(DECLARATION)
    expected = {f"?? {path.as_posix()}"}
    if side == "base":
        expected.add(f" M {MODULE.as_posix()}")
        if module.read_bytes() != original + DECLARATION:
            raise ValueError("ASR engine module overlay differs")
    if (set(git(tree, "status", "--porcelain", "--untracked-files=all").decode().splitlines())
            != expected or target.read_bytes() != data):
        raise ValueError("ASR source overlay differs")
    return {"source": SOURCE, "tree": TREE, "probe_sha256": digest(data),
            "path": path.as_posix(), "filter": FILTERS[side]}


def build_role_args(tree, target_dir, side):
    if side not in FILTERS:
        raise ValueError("unknown ASR qualification role")
    target = target_dir.resolve() / "asr-probe-qualification" / side / SOURCE
    if target.exists() or target.is_relative_to(tree.resolve()):
        raise ValueError("ASR qualification target is not fresh and isolated")
    command = ["cargo", "test", "--manifest-path", str(tree / "Cargo.toml"),
               "--target-dir", str(target), "-p", "gigastt-core",
               "--release", "--locked"]
    command += ["--lib"] if side == "base" else ["--test", "asr_revision_probe"]
    return target, command + ["--no-run", "--message-format=json"]


def executable(artifacts, tree, target, side, *, require_file=True):
    """Require actual exact Cargo executable/profile/features and role location."""
    rows = [a for a in artifacts if a.get("reason") == "compiler-artifact"
            and a.get("executable") and a.get("profile", {}).get("test")]
    finishes = [a for a in artifacts if a.get("reason") == "build-finished"]
    if len(rows) != 1 or len(finishes) != 1 or finishes[0].get("success") is not True:
        raise ValueError("missing or ambiguous ASR qualification executable")
    row = rows[0]
    expected_kind, expected_crate_type, name, path = (
        (["rlib"], ["rlib"], "gigastt_core", "crates/gigastt-core/src/lib.rs")
        if side == "base" else
        (["test"], ["bin"], "asr_revision_probe", OUTER.as_posix())
    )
    spec = row["target"]
    package = (tree / "crates/gigastt-core").as_uri() + "#2.24.0"
    if (row["package_id"] != "path+" + package or row["profile"] != PROFILE
            or sorted(row["features"]) != ROLE_FEATURES or row["fresh"] is not False
            or spec["kind"] != expected_kind or spec["crate_types"] != expected_crate_type
            or spec["name"] != name or Path(spec["src_path"]) != tree / path
            or spec.get("test") is not True):
        raise ValueError("ASR qualification artifact identity differs")
    binary = Path(row["executable"]).resolve(strict=require_file)
    if (require_file and not binary.is_file()) or not binary.is_relative_to(target.resolve()):
        raise ValueError("ASR qualification executable outside role target")
    return binary


def check_listing(output, side):
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if lines != [FILTERS[side] + ": test", "1 test, 0 benchmarks"]:
        raise ValueError("ASR qualification listing differs")


def check_invocation(output, side):
    if (output.count(f"test {FILTERS[side]} ... ok") != 1
            or output.count("test result: ok. 1 passed; 0 failed; 0 ignored;") != 1):
        raise ValueError("ASR qualification did not execute exactly one passing test")


def native_ort(artifacts):
    from performance_identity import ORT_ARCHIVE, ORT_STATIC, file_digest
    if any(k.startswith("ORT_") for k in os.environ) or any(
            k in os.environ for k in ("DOCS_RS", "CARGO_NET_OFFLINE")):
        raise ValueError("custom native ORT build environment")
    cache = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
    library = cache / "ort.pyke.io/dfbin/x86_64-unknown-linux-gnu" / ORT_ARCHIVE / "libonnxruntime.a"
    rows = [row for row in artifacts if row.get("reason") == "build-script-executed"
            and row.get("package_id") == "registry+https://github.com/rust-lang/crates.io-index#ort-sys@2.0.0-rc.15"]
    if (len(rows) != 1 or rows[0]["linked_paths"] != ["native=" + str(library.parent)]
            or rows[0]["linked_libs"] != ["stdc++", "static=onnxruntime"]
            or file_digest(library) != ORT_STATIC):
        raise ValueError("physical native archive identity differs")
    return ORT_STATIC


def check_qualification(report):
    """Additional gate, evaluated only after the original ASR check passes."""
    if len(report["cpu_affinity"]) != 2:
        raise ValueError("qualification requires exactly two pinned CPUs")
    if report["harness_sha256"] != PROBE_SHA:
        raise ValueError("qualification requires the exact original harness")
    if report["revisions"] != {"base": SOURCE, "candidate": SOURCE}:
        raise ValueError("ASR qualification needs one exact source")
    if report.get("applied_text_reviews") != []:
        raise ValueError("ASR qualification cannot use reviewed text exceptions")
    toolchain = report["qualification_toolchain"]
    if ("release: 1.100.1" not in toolchain["rustc"].splitlines()
            or "host: x86_64-unknown-linux-gnu" not in toolchain["rustc"].splitlines()
            or "commit-hash: 20ddd01716a87c0fcf06ae4752d85a4abc15bcdf" not in toolchain["rustc"].splitlines()
            or not re.fullmatch(r"cargo 1\.100\.1 \(3acc79c0c 2026-11-05\)\s*", toolchain["cargo"])):
        raise ValueError("qualification toolchain differs")
    roles = report["qualification_roles"]
    if set(roles) != set(FILTERS):
        raise ValueError("missing ASR qualification role")
    from performance_identity import ORT_STATIC
    harness = Path(__file__).with_name("asr-revision-probe.rs").read_bytes()
    for side in FILTERS:
        role = roles[side]
        seconds = role["compile_seconds"]
        if (role["source"] != SOURCE or role["tree"] != TREE or role["filter"] != FILTERS[side]
                or role["probe_sha256"] != (PROBE_SHA if side == "base" else digest(external_probe(harness)))
                or role["path"] != (INNER if side == "base" else OUTER).as_posix()
                or role["native_ort_sha256"] != ORT_STATIC
                or role["binary_sha256"] != report["binary_sha256"][side]
                or not re.fullmatch(r"[a-f0-9]{64}", role["build_jsonl_sha256"])
                or isinstance(seconds, bool) or not isinstance(seconds, (int, float))
                or not math.isfinite(seconds) or seconds <= 0):
            raise ValueError("invalid ASR qualification build evidence")
    ratio = roles["candidate"]["compile_seconds"] / roles["base"]["compile_seconds"]
    if ratio > 0.80:
        raise ValueError("dedicated ASR test compile wall improvement below 20%")
    return ratio


def verify_build_receipts(report, output):
    """Verify raw JSONL identity and exact command/target contract without rebuilding."""
    roots = []
    for side in FILTERS:
        role = report["qualification_roles"][side]
        command = role["command"]
        if len(command) < 6:
            raise ValueError("missing qualification command")
        tree = Path(command[3]).parent
        target = Path(command[5])
        if (not tree.is_absolute() or not target.is_absolute()
                or tree.name != side or not tree.parent.name.startswith("gigastt-asr-revisions-")
                or target.parts[-3:] != ("asr-probe-qualification", side, SOURCE)):
            raise ValueError("qualification source/target location differs")
        if not target.is_dir() or not (target / "release").is_dir():
            raise ValueError("qualification target unavailable")
        expected = ["cargo", "test", "--manifest-path", str(tree / "Cargo.toml"),
                    "--target-dir", str(target), "-p", "gigastt-core",
                    "--release", "--locked"]
        expected += ["--lib"] if side == "base" else ["--test", "asr_revision_probe"]
        if command != expected + ["--no-run", "--message-format=json"]:
            raise ValueError("qualification command differs")
        roots.append((tree.parent, target.parent.parent))
        raw = (output / f"{side}-build.jsonl").read_bytes()
        if digest(raw) != role["build_jsonl_sha256"]:
            raise ValueError("physical build receipt changed")
        rows = [json.loads(line) for line in raw.splitlines() if line.startswith(b"{")]
        binary = executable(rows, tree, target, side)
        from performance_identity import file_digest
        if file_digest(binary) != role["binary_sha256"] or native_ort(rows) != role["native_ort_sha256"]:
            raise ValueError("physical build identity no longer matches")
    if roots[0] != roots[1]:
        raise ValueError("qualification source/target roots differ")
