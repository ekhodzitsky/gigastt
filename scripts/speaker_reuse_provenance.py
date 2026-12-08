"""Immutable inputs, Cargo artifacts and runtime witness for speaker reuse."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from revision_build import build, executable_record

ORACLE = "inference::diarization::model_tests::test_speaker_quality_and_latency_against_cpu_oracle"
RESOURCE = "inference::diarization::model_tests::test_speaker_resource_probe"
GROUP = (("oracle", ORACLE), ("production", RESOURCE), ("legacy-tract", RESOURCE))
BUILD_ARGS = ["test", "-p", "gigastt-core", "--release", "--locked", "--lib", "--no-run"]
MODEL_SHA = "3955447b0499dc9e0a4541a895df08b03c69098eba4e56c02b5603e9f7f4fcbb"
MODULE = Path("crates/gigastt-core/src/inference/diarization.rs")
HARNESS_FILE = MODULE.with_name("speaker_revision_probe.rs")
HARNESS = Path("scripts/speaker-revision-probe.rs")
INJECTION = (b'\n#[cfg(all(test, feature = "file-decode", target_os = "linux"))]\n'
             b'#[path = "speaker_revision_probe.rs"]\nmod revision_probe;\n')
INPUTS = (Path("Cargo.lock"), Path("Cargo.toml"),
          Path("crates/gigastt-core/Cargo.toml"),
          MODULE.parent / "diarization/model_tests.rs",
          MODULE.parent / "diarization/speaker-embeddings.f32le",
          HARNESS,
          *(Path("crates/gigastt/tests/fixtures") / f"golos_{i:02}.wav" for i in range(3)))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def test_artifact(receipt):
    # The package explicitly declares [lib] crate-type = ["rlib"]. Cargo
    # reports this in target.kind even for its executable test harness.
    tests = [a for a in receipt["executables"] if a["test"] is True]
    if len(tests) != 1 or tests[0]["target"] != "gigastt_core" or tests[0]["kind"] != ["rlib"]:
        raise ValueError("expected exactly one core library test executable")
    item = tests[0]
    if executable_record(item["path"], receipt["target_dir"])["sha256"] != item["sha256"]:
        raise ValueError("test artifact bytes differ from Cargo receipt")
    return Path(item["path"]).resolve()


def parse_linkage(log):
    """Resolve regular DT_NEEDED/loader entries, ignoring only virtual vDSO."""
    closure = {}
    for line in log.splitlines():
        line = line.strip()
        if not line:
            continue
        if re.fullmatch(r"linux-vdso\.so\.\d+ \(0x[0-9a-fA-F]+\)", line):
            continue
        match = re.fullmatch(r"(?:(\S+) => )?(/[^ ]+) \(0x[0-9a-fA-F]+\)", line)
        if not match:
            raise ValueError(f"unresolved or unrecognized native dependency: {line}")
        name, path = match.groups()
        name = name or path
        if name in closure:
            raise ValueError(f"duplicate native dependency: {name}")
        resolved = Path(path).resolve(strict=True)
        if not resolved.is_file():
            raise ValueError("native dependency is not a regular file")
        closure[name] = {"path": str(resolved), "sha256": file_digest(resolved)}
    if not closure:
        raise ValueError("missing dynamic dependency closure")
    return closure


def git(source, *args, budget=None):
    timeout = 15 if budget is None else min(15, budget.timeout())
    return subprocess.check_output(["git", "-C", str(source), *args], timeout=timeout)


def source_identity(source, injected, budget=None):
    source = source.resolve(strict=True)
    def read(*args):
        return git(source, *args, budget=budget)

    revision = read("rev-parse", "HEAD").decode().strip()
    tree = read("rev-parse", "HEAD^{tree}").decode().strip()
    changed = set(read("diff", "--name-only", "HEAD").decode().splitlines())
    untracked = set(read("ls-files", "--others", "--exclude-standard").decode().splitlines())
    if changed != ({str(MODULE)} if injected else set()):
        raise ValueError("unexpected tracked source change")
    if untracked != ({str(HARNESS_FILE)} if injected else set()):
        raise ValueError("unexpected untracked source input")
    pinned = {}
    for rel in INPUTS:
        raw = (source / rel).read_bytes()
        if raw != read("show", f"HEAD:{rel}"):
            raise ValueError(f"changed pinned source input: {rel}")
        pinned[str(rel)] = digest(raw)
    original = read("show", f"HEAD:{MODULE}")
    expected = original + INJECTION if injected else original
    if (source / MODULE).read_bytes() != expected:
        raise ValueError("unexpected injected module bytes")
    if injected and file_digest(source / HARNESS_FILE) != pinned[str(HARNESS)]:
        raise ValueError("injected harness differs from tracked harness")
    return {"revision": revision, "tree": tree,
            "tracked_diff_sha256": digest(read("diff", "--binary", "HEAD")),
            "inputs": pinned, "injected": injected}


def build_identity():
    tools = {name: subprocess.check_output([name, "-Vv"], timeout=15, text=True)
             for name in ("rustc", "cargo")}
    # Do not include secrets or arbitrary process environment in evidence.
    # These are compiler/linker inputs; role-specific target directory is excluded.
    allowed = ("RUSTFLAGS", "RUSTUP_TOOLCHAIN", "RUSTC", "RUSTC_WRAPPER",
               "RUSTC_WORKSPACE_WRAPPER", "CARGO_ENCODED_RUSTFLAGS", "CARGO_BUILD_TARGET",
               "CARGO_BUILD_JOBS", "CARGO_INCREMENTAL", "CC", "CXX", "CFLAGS", "CXXFLAGS",
               "LDFLAGS", "ORT_LIB_PATH", "ORT_DYLIB_PATH", "OPENSSL_DIR",
               "OPENSSL_INCLUDE_DIR", "OPENSSL_LIB_DIR")
    env = {k: digest(v.encode()) for k, v in os.environ.items()
           if k != "CARGO_TARGET_DIR"
           and (k in allowed or k.startswith(("CARGO_PROFILE_", "CARGO_TARGET_")))}
    return {"tools": tools, "env": env, "cargo_args": BUILD_ARGS}


def cargo_test_signature(log, executable, *, expected_fresh=False):
    events = []
    with Path(log).open() as stream:
        for line in stream:
            if not line.startswith("{"):
                continue
            event = json.loads(line)
            if (event.get("reason") == "compiler-artifact" and event.get("executable")
                    and event.get("profile", {}).get("test") is True):
                events.append(event)
    if len(events) != 1:
        raise ValueError("expected one executable libtest in Cargo JSON")
    event = events[0]
    if (Path(event["executable"]).resolve(strict=True) != executable
            or event["target"]["name"] != "gigastt_core" or event["target"]["kind"] != ["rlib"]
            or event["fresh"] is not expected_fresh):
        raise ValueError("Cargo JSON test executable identity differs")
    return {"features": sorted(event["features"]), "profile": event["profile"]}


def ort_archive(log):
    events = []
    with Path(log).open() as stream:
        for line in stream:
            if not line.startswith("{"):
                continue
            record = json.loads(line)
            if (record.get("reason") == "build-script-executed"
                    and re.search(r"(?:#|/)ort-sys@2\.0\.0-rc\.15$", record.get("package_id", ""))):
                events.append(record)
    if len(events) != 1 or "static=onnxruntime" not in events[0]["linked_libs"]:
        raise ValueError("expected one pinned static ONNX Runtime build-script receipt")
    paths = [Path(item.removeprefix("native=")) / "libonnxruntime.a"
             for item in events[0]["linked_paths"] if item.startswith("native=")]
    archives = [path.resolve(strict=True) for path in paths if path.is_file()]
    if len(archives) != 1:
        raise ValueError("missing or ambiguous linked ONNX Runtime archive")
    return {"path": str(archives[0]), "sha256": file_digest(archives[0])}


def build_speaker_role(source, target, output, *, injected):
    """Replace an existing build role with the same command and richer receipt.

    The caller owns the ordinary 60-minute job timeout; never use this to build
    a fourth executable. No model is executed here.
    """
    source = Path(source).resolve(strict=True)
    before = source_identity(source, injected)
    identity = build_identity()
    started = time.monotonic()
    recorded = build(source, target, BUILD_ARGS, output)
    elapsed = time.monotonic() - started
    if source_identity(source, injected) != before or build_identity() != identity:
        raise ValueError("source or build identity changed during build")
    if (recorded["source_revision"] != before["revision"]
            or recorded["source_tree"] != before["tree"]
            or recorded["tracked_diff_sha256"] != before["tracked_diff_sha256"]):
        raise ValueError("source identity differs from Cargo receipt")
    executable = test_artifact(recorded)
    if any(item.get("fresh") is not False for item in recorded["executables"] if item["test"]):
        raise ValueError("diagnostic requires a fresh candidate test executable")
    return {**recorded, "source": str(source), "identity": before,
            "build_identity": identity, "build_wall_seconds": elapsed,
            "ort_archive": ort_archive(output),
            "cargo_test_signature": cargo_test_signature(output, executable),
            "cargo_jsonl": str(Path(output).resolve()),
            "cargo_jsonl_sha256": file_digest(Path(output))}


def verify_roles(ordinary, injected, copied, budget=None):
    first, second = ordinary["identity"], injected["identity"]
    if first["injected"] is not False or second["injected"] is not True:
        raise ValueError("incorrect diagnostic role")
    for key in ("revision", "tree", "inputs"):
        if first[key] != second[key]:
            raise ValueError(f"incomparable role identity: {key}")
    if ordinary["build_identity"] != injected["build_identity"]:
        raise ValueError("incomparable compiler/flags")
    old_target = Path(ordinary["target_dir"]).resolve(strict=True)
    new_target = Path(injected["target_dir"]).resolve(strict=True)
    # Preserve the existing ordinary target/ and nested revision role layout.
    # The nested role has its own Cargo profile/cache directories; never admit
    # a candidate target nested under ordinary release/, debug/, or arbitrary paths.
    approved_nested = (old_target / "speaker-builds" / "candidate" / second["revision"]
                       / second["inputs"][str(HARNESS)])
    if (old_target == new_target or old_target.is_relative_to(new_target)
            or (new_target.is_relative_to(old_target) and new_target != approved_nested)
            or Path(ordinary["source"]).resolve() == Path(injected["source"]).resolve()):
        raise ValueError("diagnostic requires distinct existing role source/target namespaces")
    for role in (ordinary, injected):
        expected = role["identity"]
        log = Path(role["cargo_jsonl"])
        if file_digest(log) != role["cargo_jsonl_sha256"] or ort_archive(log) != role["ort_archive"]:
            raise ValueError("native archive or Cargo artifact log changed")
        if source_identity(Path(role["source"]), expected["injected"], budget) != expected:
            raise ValueError("role source changed after build")
        if (role["source_revision"], role["source_tree"], role["tracked_diff_sha256"]) != (
                expected["revision"], expected["tree"], expected["tracked_diff_sha256"]):
            raise ValueError("role source does not match receipt")
    if ordinary["ort_archive"] != injected["ort_archive"]:
        raise ValueError("linked static ONNX Runtime archive differs between roles")
    for role in (ordinary, injected):
        if any(item.get("fresh") is not False for item in role["executables"] if item["test"]):
            raise ValueError("diagnostic requires fresh role test executables")
    first_bin, second_bin = test_artifact(ordinary), test_artifact(injected)
    if first_bin.is_relative_to(new_target):
        raise ValueError("ordinary executable belongs to injected candidate target")
    for role, binary in ((ordinary, first_bin), (injected, second_bin)):
        if cargo_test_signature(role["cargo_jsonl"], binary) != role["cargo_test_signature"]:
            raise ValueError("Cargo test feature/profile receipt changed")
    if ordinary["cargo_test_signature"] != injected["cargo_test_signature"]:
        raise ValueError("incomparable actual Cargo test features or profile")
    copied = Path(copied).resolve(strict=True)
    if file_digest(copied) != file_digest(second_bin):
        raise ValueError("copied candidate executable differs from Cargo artifact")
    return first_bin, second_bin, copied


def verify_ordinary_reuse(receipt_path, log):
    receipt = json.loads(Path(receipt_path).read_text())
    executable = test_artifact(receipt)
    current = cargo_test_signature(log, executable, expected_fresh=True)
    if current != receipt["cargo_test_signature"]:
        raise ValueError("ordinary test feature/profile changed after first compilation")


def runtime_witness(output, argv):
    """Cargo runner used only for the existing exact ordinary listing.

    This preserves the Cargo-provided environment and argv for actual listing.
    It is not a measured process, and must not wrap the original timing tests.
    """
    if len(argv) != 5 or argv[1:] != [ORACLE, "--ignored", "--exact", "--list"]:
        raise ValueError("unexpected witness invocation")
    binary = Path(argv[0]).resolve(strict=True)
    witness = {"binary": str(binary), "binary_sha256": file_digest(binary),
               "cwd": str(Path.cwd().resolve()), "args": argv[1:],
               "library_path": os.environ.get("LD_LIBRARY_PATH")}
    if any(name in os.environ for name in ("LD_PRELOAD", "LD_AUDIT", "ORT_DYLIB_PATH",
                                            "POLYVOICE_SESSION_POOL_SIZE", "POLYVOICE_INTRA_THREADS",
                                            "GIGASTT_SPEAKER_RESOURCE_BACKEND")):
        raise ValueError("unexpected ordinary Cargo runtime override")
    with Path(output).open("x") as stream:
        json.dump(witness, stream, indent=2)
        stream.write("\n")
    os.execv(str(binary), [str(binary), *argv[1:]])


def verify_witness(witness, ordinary, binary):
    required = {"binary", "binary_sha256", "cwd", "args", "library_path"}
    if set(witness) != required:
        raise ValueError("missing or unexpected runtime witness fields")
    # Cargo executes unit tests in the package root, not necessarily the
    # workspace root. Require that exact package directory.
    package = Path(ordinary["source"]).resolve() / "crates/gigastt-core"
    if (Path(witness["binary"]).resolve(strict=True) != binary
            or witness["binary_sha256"] != file_digest(binary)
            or Path(witness["cwd"]).resolve(strict=True) != package
            or witness["args"] != [ORACLE, "--ignored", "--exact", "--list"]):
        raise ValueError("ordinary runtime witness differs from Cargo artifact or invocation")
    if witness["library_path"] is not None and not isinstance(witness["library_path"], str):
        raise ValueError("invalid ordinary runtime library path")
    return witness["library_path"]



if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--verify-ordinary":
        verify_ordinary_reuse(sys.argv[2], sys.argv[3])
    elif len(sys.argv) >= 4 and sys.argv[1] == "--witness":
        runtime_witness(sys.argv[2], sys.argv[3:])
    else:
        raise SystemExit("usage: speaker_reuse_provenance.py --verify-ordinary RECEIPT LOG "
                         "or --witness OUTPUT EXECUTABLE TEST ...")
