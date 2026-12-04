"""One gated native API-v24 probe on the exact v3 encoder warmup tensors."""
from argparse import ArgumentParser
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
import lzma
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
import unittest

KIT = Path(__file__).resolve().parent
BASE = "978256762fb043c933ed63f14ea3be9c22d1de57"
STOCK_ASSIGNMENT = "8190668c0bee8731c35c22f63772e3263d5e291420709303794f864006256d75"
STOCK_INPUT = "3dde35da5723985e2cd13330133e7a5cb86918a8ea1f7ba14fbfd3f313930200"
WARMUP = {
    "warmup-mel.f32le": "34ebc1173d929b7a83b95d66c93dbd0a21bcdd591c0d9b5131a513b53396386c",
    "warmup-length.i64le": "e5fa955a6229fd3a588454c68fa6398c3cf02d476de47d92ae5f592261e5f2da",
}
NATIVE = {
    "1.31.0": ("402979a", "4033efca0e6c1606bd2ec3870d4cb19d0dba0ad0160dbfb616e66cae969ed68c",
               "8a9d7b9ce57feaa0456df9b5c158c4c0ff948925edb58f523126a3bf27136641"),
    "1.28.0": ("da9b5e3", "6934874e2e953576d9c1db47ff1af39c62c4f4220dbe6f988e131f72879674c7",
               "d68759bf6c644dd5c6cb4e735699fba89e431b49ca588f73c11ee1c48ba838b3"),
}
ABI_CRATE = "cf211e3776eea6aec988552fa118dd746d70e1b1e5e244058d1c98015f3e5872"
RUSTC_COMMIT = "20ddd01716a87c0fcf06ae4752d85a4abc15bcdf"
COREML = "CoreMLExecutionProvider"

class Stop(ValueError):
    pass

def guard(ok, code):
    if not ok:
        raise Stop(code)

def load_baseline():
    spec = spec_from_file_location("baseline_tools", KIT / "baseline-runner.py")
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def fetch(url, output, expected, limit, common):
    subprocess.run(["curl", "--fail", "--location", "--proto", "=https", "--silent", "--show-error",
                    "--max-filesize", str(limit), "--max-time", "120", "--output", output, url],
                   check=True, timeout=125)
    guard(common.digest(output) == expected, "download_identity")

def archive_library(root, version, common):
    _commit, archive, library = NATIVE[version]
    packed = root / f"{version}.tar.lzma2"
    url = f"https://cdn.pyke.io/0/pyke:ort-rs/ms@{version}/aarch64-apple-darwin+coreml.tar.lzma2"
    fetch(url, packed, archive, 12 * 1024**2, common)
    target = root / f"libonnxruntime-{version}.a"
    filters = [{"id": lzma.FILTER_LZMA2, "dict_size": 64 * 1024**2}]
    with lzma.open(packed, format=lzma.FORMAT_RAW, filters=filters) as raw, tarfile.open(fileobj=raw, mode="r|") as tar:
        for member in tar:
            if member.name.removeprefix("./") != "libonnxruntime.a":
                continue
            guard(member.isfile() and 0 < member.size <= 96 * 1024**2, "static_archive_member")
            with target.open("xb") as file:
                shutil.copyfileobj(tar.extractfile(member), file)
            break
    guard(target.is_file() and common.digest(target) == library, "static_library_identity")
    return target

def build_binaries(root, common):
    crate = root / "ort-sys.crate"
    fetch("https://static.crates.io/crates/ort-sys/ort-sys-2.0.0-rc.13.crate", crate, ABI_CRATE, 512 * 1024, common)
    binding = root / "binding"
    binding.mkdir()
    with tarfile.open(crate) as tar:
        for item in ("lib.rs", "stub.rs", "link_error.rs", "version.rs"):
            member = tar.getmember(f"ort-sys-2.0.0-rc.13/src/{item}")
            guard(member.isfile() and member.size <= 512 * 1024, "abi_source_member")
            (binding / item).write_bytes(tar.extractfile(member).read())
    flags = [arg for num in range(18, 25) for arg in ("--cfg", f'feature="api-{num}"')]
    rlib = root / "libort_sys.rlib"
    subprocess.run(["rustc", "--edition=2024", "--crate-name", "ort_sys", "--crate-type", "rlib", *flags,
                    binding / "lib.rs", "-o", rlib], check=True, timeout=45)
    harness = root / "libdirect_encoder.a"
    std = subprocess.run(["rustc", "--edition=2024", "--crate-type", "staticlib", "-C", "panic=abort",
                          "-C", "opt-level=2", "--extern", f"ort_sys={rlib}", KIT / "direct-encoder.rs",
                          "-o", harness, "--print", "native-static-libs"], capture_output=True, text=True,
                         check=True, timeout=60)
    matches = re.findall(r"^note: native-static-libs: (.+)$", std.stderr, re.MULTILINE)
    guard(len(matches) == 1, "rust_native_link_closure")
    std_libs = shlex.split(matches[0])
    allowed_libs = {"-lSystem", "-lc", "-lm", "-liconv", "-lobjc", "-lresolv", "-lpthread", "-ldl",
                    "Security", "CoreFoundation", "Foundation", "SystemConfiguration", "-framework"}
    guard(set(std_libs) <= allowed_libs, "rust_native_link_flags")
    entry = root / "entry.o"
    subprocess.run(["xcrun", "--sdk", "macosx", "clang", "-std=c17", "-Wall", "-Wextra", "-Werror",
                    "-mmacosx-version-min=15.0", "-c", KIT / "direct-entry.c", "-o", entry], check=True, timeout=30)
    binaries = {}
    for version in NATIVE:
        archive = archive_library(root, version, common)
        binary = root / f"direct-{version}"
        subprocess.run(["xcrun", "--sdk", "macosx", "clang++", "-mmacosx-version-min=15.0", entry,
                        harness, archive, "-framework", "Foundation", "-framework", "CoreML",
                        *std_libs, "-o", binary], check=True, timeout=90)
        links = subprocess.check_output(["otool", "-L", binary], text=True, timeout=15).splitlines()[1:]
        guard(not any("onnxruntime" in x.lower() for x in links), "unexpected_dynamic_ort")
        # Keep the model-free entrypoint local to preflight; never arm an encoder here.
        probe = subprocess.run([binary, "--abi-only"], capture_output=True, text=True, check=True, timeout=15)
        native_identity(version, probe.stdout + probe.stderr)
        binaries[version] = binary
    return binaries, {"ffi_archive_sha256": common.digest(harness), "entry_object_sha256": common.digest(entry)}

def native_identity(version, log):
    guard(re.findall(r"^probe:version ([^\r\n]+)$", log, re.MULTILINE) == [version],
          "native_ort_version")
    build = re.findall(r"^probe:native ([^\r\n]+)$", log, re.MULTILINE)
    guard(len(build) == 1 and f"git-commit-id={NATIVE[version][0]}" in build[0], "native_ort_build")

def gate_stock(arm):
    guard(arm["exit"] == 1 and arm["failure_stage"] == "encoder_run"
          and arm["apple_error_code"] == -1 and arm["historical_failure"]
          and arm["ordered_assignments"] == STOCK_ASSIGNMENT and arm["historical_input"] == STOCK_INPUT,
          "stock_match_failed")

def execute(version, binary, root, models, warmup, receipt, baseline, common, old):
    arm_dir = root / "active-arm"
    arm_dir.mkdir(mode=0o700)
    cache = models / "coreml_cache"
    guard(not os.path.lexists(cache), "coreml_cache_not_cold")
    result = {"cold_cache": True, "binary_sha256": common.digest(binary)}
    receipt["arms"][version] = result
    receipt["arm_launch_attempts"].append(version)
    common.record_summary(root, receipt)
    log = arm_dir / "probe.log"
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("ORT_", "DYLD_", "GIGASTT_"))}
    with log.open("xb") as stream:
        completed = subprocess.run([binary, models / "v3_rnnt_encoder_int8.onnx", arm_dir,
                                    warmup / "warmup-mel.f32le", warmup / "warmup-length.i64le"],
                                   env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=120)
    result["exit"] = completed.returncode
    if os.path.lexists(cache):
        guard(cache.is_dir() and not cache.is_symlink(), "coreml_cache_invalid")
        cache.rename(arm_dir / "generated-coreml-cache")
    arm = root / f"arm-{version}"
    arm_dir.rename(arm)
    log = arm / "probe.log"
    guard(log.stat().st_size <= 8 * 1024**2, "native_log_limit")
    text = log.read_text(errors="replace")
    native_identity(version, text)
    result["native_commit"] = NATIVE[version][0]
    result["fallback_detected"] = bool(baseline.FALLBACK.search(text))
    guard(not result["fallback_detected"], "whole_session_cpu_fallback")
    ordered, counts = common.assignment_digest(arm / "assignments.json")
    result |= {"ordered_assignments": ordered, "coreml_groups": counts[COREML], "cpu_groups": counts[baseline.CPU]}
    guard(counts[COREML] > 0, "missing_coreml_placement")
    profiles = list(arm.glob("encoder*.json"))
    guard(len(profiles) == 1 and profiles[0].stat().st_size <= 32 * 1024**2
          and text.splitlines().count("probe:profile-complete") == 1, "missing_complete_profile")
    events = json.loads(profiles[0].read_bytes())
    guard(isinstance(events, list) and len(events) <= 32_768 and all(isinstance(row, dict) for row in events),
          "invalid_profile")
    result["profile_sha256"] = common.digest(profiles[0])
    errors = re.findall(r"^probe:failed (\w+)$", text, re.MULTILINE)
    result["failure_stage"] = errors[0] if len(errors) == 1 else None
    if completed.returncode != 0:
        failed = baseline.typed_native_failure(events, text, old, common)
        event = common.target_event(events, old.FAILURE, failed_warmup_only=True) if failed["historical_target_seen"] else None
        result |= {"apple_error_code": failed["apple_error_code"], "historical_failure": bool(event),
                   "historical_input": event["input_types_shapes"] if event else None,
                   "native_failure": failed}
    else:
        guard(re.findall(r"^probe:finite-outputs (\d+) (\d+)$", text, re.MULTILINE) == [("2", "1")],
              "encoder_output_guard")
        runs = [bounds for row in events if row.get("cat") == "Session" and row.get("ph") == "X"
                and row.get("name") == "model_run" and (bounds := common.time_bounds(row)) is not None]
        guard(len(runs) == 1, "unexpected_encoder_run_count")
        start, end = runs[0]
        actual = [(name, inputs, outputs) for ep, name, (begin, finish), inputs, outputs
                  in baseline.typed_kernels(events, common)
                  if ep == COREML and outputs is not None and start <= begin <= finish <= end]
        guard(bool(actual), "missing_completed_coreml_kernel")
        result |= {"finite_output_count": 2, "completed_coreml_kernels": len(actual),
                   "completed_kernel_io_sha256": common.json_digest(actual),
                   "historical_target_io": sorted({(i, o) for n, i, o in actual if n == old.FAILURE + "_kernel_time"})}
    common.record_summary(root, receipt)
    return result

def run(root, source, warmup, receipt, baseline, common, old):
    common.phase(root, receipt, "host_and_input_preflight")
    macos = platform.mac_ver()[0]
    guard(platform.system() == "Darwin" and platform.machine() == "arm64" and macos == "15.8.2", "host_identity")
    receipt["macos"] = macos
    models = common.historical_model_directory(root)
    guard(shutil.disk_usage(root).free >= 4 * 1024**3, "disk_guard")
    old.ROOT = source
    guard(old.git("rev-parse", "HEAD") == BASE and not old.git("diff", "--name-only")
          and not old.git("diff", "--cached", "--name-only"), "source_identity")
    guard(common.digest(source / old.PUBLIC_KEY) == old.PUBLIC_KEY_SHA, "public_key_identity")
    for name, pin in WARMUP.items():
        guard(common.digest(warmup / name) == pin, "warmup_identity")
    receipt["warmup"] = WARMUP
    receipt["historical_encoder_path_sha256"] = hashlib.sha256(
        os.fsencode(models / "v3_rnnt_encoder_int8.onnx")).hexdigest()
    rustc = subprocess.check_output(["rustc", "-vV"], text=True, timeout=15).splitlines()
    guard(f"commit-hash: {RUSTC_COMMIT}" in rustc and "host: aarch64-apple-darwin" in rustc, "rustc_identity")
    receipt["rustc_commit"] = RUSTC_COMMIT
    sdk = subprocess.check_output(["xcrun", "--sdk", "macosx", "--show-sdk-version"], text=True, timeout=15).strip()
    guard(sdk == "15.5", "sdk_identity")
    receipt["sdk"] = sdk

    common.phase(root, receipt, "direct_link_preflight")
    binaries, identity = build_binaries(root, common)
    receipt["build"] = identity | {"abi_crate_sha256": ABI_CRATE, "static_native": NATIVE}
    common.phase(root, receipt, "signed_encoder_preflight")
    models.parent.mkdir(mode=0o700)
    models.mkdir(mode=0o700)
    name = "v3_rnnt_encoder_int8.onnx"
    old.fetch_model(models, name, old.MODELS[name], time.monotonic() + 135)
    receipt["signed_encoder_sha256"] = old.MODELS[name][1]
    common.phase(root, receipt, "ort_131_stock")
    first = execute("1.31.0", binaries["1.31.0"], root, models, warmup, receipt, baseline, common, old)
    gate_stock(first)
    guard(all(common.digest(warmup / file) == sha for file, sha in WARMUP.items()), "warmup_mutated")
    common.phase(root, receipt, "ort_128_conditional")
    second = execute("1.28.0", binaries["1.28.0"], root, models, warmup, receipt, baseline, common, old)
    guard(common.digest(models / name) == old.MODELS[name][1]
          and all(common.digest(warmup / file) == sha for file, sha in WARMUP.items()), "input_mutated")
    if second["exit"] == 0:
        receipt["class"] = "ORT_128_COREML_ENCODER_CONFIRMED"
    else:
        guard(second["exit"] == 1 and second["failure_stage"] == "encoder_run", "ort128_not_an_encoder_run_failure")
        receipt["class"] = "ORT_128_TYPED_COREML_ENCODER_FAILURE"
    common.record_summary(root, receipt)

class Controls(unittest.TestCase):
    def test_stock_gate_requires_exact_failure_assignment_and_input(self):
        arm = {"exit": 1, "failure_stage": "encoder_run", "apple_error_code": -1, "historical_failure": True,
               "ordered_assignments": STOCK_ASSIGNMENT, "historical_input": STOCK_INPUT}
        gate_stock(arm)
        for key, value in (("exit", 0), ("apple_error_code", 0), ("historical_failure", False),
                           ("ordered_assignments", "f"*64), ("historical_input", "f"*64)):
            with self.subTest(field=key), self.assertRaisesRegex(Stop, "stock_match_failed"):
                gate_stock(arm | {key: value})

    def test_native_version_and_commit(self):
        native_identity("1.31.0", "probe:version 1.31.0\nprobe:native git-commit-id=402979a\n")
        with self.assertRaisesRegex(Stop, "native_ort_build"):
            native_identity("1.28.0", "probe:version 1.28.0\nprobe:native git-commit-id=402979a\n")

if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        unittest.main(argv=sys.argv[:1])
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--warmup", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(mode=0o700)
    root = args.output.resolve()
    baseline = load_baseline()
    common = baseline.common_helpers()
    old = common.load_module("probe-bootstrap")
    receipt = {"mode": "direct_api24_encoder", "class": "INCONCLUSIVE", "arms": {}, "arm_launch_attempts": []}
    try:
        run(root, args.source.resolve(), args.warmup.resolve(), receipt, baseline, common, old)
    except (ValueError, TypeError, OSError, tarfile.TarError, lzma.LZMAError, subprocess.SubprocessError) as error:
        receipt["class"] = "INCONCLUSIVE"
        if isinstance(error, (Stop, baseline.Inconclusive, common.WitnessFailure)):
            receipt["failure_code"] = str(error)
        common.record_summary(root, receipt)
        sys.exit(1)
