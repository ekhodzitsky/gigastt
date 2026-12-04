"""Validate real CoreML encoder execution on the sealed historical ORT 1.28 source."""
from argparse import ArgumentParser
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

KIT = Path(__file__).resolve().parent
SOURCE = "29c42e71606e25c539b5303c3aa9da00528b70d1"
TREE = "757071de1129248f28c3269e7cd40f2cf6e4a4fa"
LOCK = "4dab3c208e86d326212a12e1f893b17b93b3105734e9b1270bc14bb0c946a17c"
ARCHIVE = "6934874e2e953576d9c1db47ff1af39c62c4f4220dbe6f988e131f72879674c7"
LIBRARY = "d68759bf6c644dd5c6cb4e735699fba89e431b49ca588f73c11ee1c48ba838b3"
RUST_COMMIT = "58cf8f9c35b355199727627d07ae34a4e2846d67"
RUST_VERSION = "rustc 1.99.1 (58cf8f9c3 2026-10-13)"
RUST_TOOLCHAIN = "1.99.1-aarch64-apple-darwin"
NATIVE = ("git-branch=rel-1.28.0", "git-commit-id=da9b5e3")
HELPER_SHA = "91efab7c1e683fabb317e8a8301d2ba4b9bfcd824cecf4715f612ac5583b0858"
TEXT = "шестьдесят тысяч тенге сколько будет стоить"
CPU = "CPUExecutionProvider"
COREML = "CoreMLExecutionProvider"
PHASES = ("source_and_provider", "engine_load_and_warmup", "file_transcription")
DECISIVE = ("COREML_ORT_128_FILE_EXECUTION_CONFIRMED", "COREML_ORT_128_TYPED_FAILURE_CPU_PASSED")
FALLBACK = re.compile(r"(?:falling back to CPU execution provider|fall back to CPU EP|EP Error.*Falling back)", re.I)

class Inconclusive(ValueError):
    pass

def guard(condition, code):
    if not condition:
        raise Inconclusive(code)

def common_helpers():
    path = KIT / "draft-runner.py"
    guard(hashlib.sha256(path.read_bytes()).hexdigest() == HELPER_SHA, "helper_identity")
    spec = spec_from_file_location("coreml_common", path)
    common = module_from_spec(spec)
    spec.loader.exec_module(common)
    return common

def clang_runtime(clang):
    result = subprocess.check_output([clang, "--print-search-dirs"], text=True, timeout=15)
    roots = [line.removeprefix("libraries: =") for line in result.splitlines() if line.startswith("libraries: =")]
    guard(len(roots) == 1 and Path(roots[0]).is_absolute(), "clang_search_directory")
    runtime = Path(roots[0]) / "lib/darwin"
    guard((runtime / "libclang_rt.osx.a").is_file(), "clang_runtime_missing")
    return str(runtime)

def static_link_attestation(lines, built, native, clang_lib):
    search = f"native={native}"
    tagged = "[ort-sys 2.0.0-rc.13] cargo:"
    search_prefix = tagged + "rustc-link-search="
    lib_prefix = tagged + "rustc-link-lib="
    searches = [line.strip().removeprefix(search_prefix) for line in lines if line.startswith(search_prefix)]
    libraries = [line.strip().removeprefix(lib_prefix) for line in lines if line.startswith(lib_prefix)]
    allowed_libs = {"c++", "framework=Foundation", "framework=CoreML", "clang_rt.osx", "static=onnxruntime"}
    guard(searches == [clang_lib, search], "rc13_tagged_link_paths")
    guard(built["linked_paths"] in ([clang_lib, search], [f"all={clang_lib}", search]), "rc13_cargo_link_paths")
    guard(len(libraries) == len(allowed_libs) and set(libraries) == allowed_libs
          and built["linked_libs"] == libraries, "rc13_link_libraries")
    return hashlib.sha256("\n".join(searches + libraries).encode()).hexdigest()

def model_run_windows(events, logs, common):
    fences = re.findall(r"^probe:encoder-run (warmup|file)$", logs, re.MULTILINE)
    runs = sorted(window for event in events
                  if event.get("cat") == "Session" and event.get("ph") == "X"
                  and event.get("name") == "model_run" and (window := common.time_bounds(event)) is not None)
    guard(len(fences) == len(runs) and 2 <= len(runs) <= 16, "encoder_run_phase_count")
    guard(fences == sorted(fences, reverse=True) and {"warmup", "file"} == set(fences), "encoder_phase_order")
    guard(all(start < end for start, end in runs)
          and all(first[1] <= second[0] for first, second in zip(runs, runs[1:])), "encoder_run_overlap")
    return list(zip(fences, runs))

def typed_kernels(events, common):
    kernels = []
    for event in events:
        if event.get("cat") != "Node" or event.get("ph") != "X":
            continue
        bounds = common.time_bounds(event)
        args, name = event.get("args"), event.get("name")
        if bounds is None or not isinstance(args, dict) or not isinstance(name, str) or not name.endswith("_kernel_time"):
            continue
        provider = args.get("provider")
        if provider not in (CPU, COREML) or provider == COREML and not name.startswith(COREML + "_"):
            continue
        inputs = common.shape_digest(args.get("input_type_shape"))
        outputs = common.shape_digest(args.get("output_type_shape"))
        if inputs:
            kernels.append((provider, name, bounds, inputs, outputs))
    return kernels

def phase_evidence(events, logs, provider, historical, common):
    runs = model_run_windows(events, logs, common)
    kernels = typed_kernels(events, common)
    guard(provider != CPU or not any(kernel[0] == COREML for kernel in kernels), "cpu_accelerator_kernel")
    observations = {"warmup": [], "file": []}
    for phase, (start, end) in runs:
        completed = [(name, inputs, outputs) for found, name, (begin, finish), inputs, outputs in kernels
                     if found == provider and outputs is not None and start <= begin <= finish <= end]
        guard(bool(completed), f"{phase}_typed_kernel_missing")
        observations[phase].extend(completed)
    return {phase: {
        "run_count": sum(name == phase for name, _bounds in runs),
        "typed_kernel_count": len(entries),
        "io_profile_sha256": common.json_digest(entries),
        "historical_target_io": sorted({(inputs, outputs) for name, inputs, outputs in entries
                                        if name == historical + "_kernel_time"}),
    } for phase, entries in observations.items()}

def typed_native_failure(events, logs, old, common):
    failures = set()
    for line in logs.splitlines():
        if not line.startswith("probe:ort "):
            continue
        error = old.COREML_NODE_ERROR.fullmatch(line)
        if error and (apple := old.COREML_PREDICTION.fullmatch(error["message"])):
            failures.add((error["node"], int(apple[1])))
    guard(len(failures) == 1, "coreml_error_witness_missing")
    node, code = failures.pop()
    matching = [(inputs, outputs) for provider, name, _bounds, inputs, outputs in typed_kernels(events, common)
                if provider == COREML and name == node + "_kernel_time"]
    guard(len(matching) == 1, "failed_kernel_profile_missing")
    return {"apple_error_code": code, "historical_target_seen": node == old.FAILURE,
            "failed_node_sha256": hashlib.sha256(node.encode()).hexdigest(),
            "input_types_shapes_sha256": matching[0][0], "output_types_shapes_sha256": matching[0][1]}

def run_arm(role, binary, root, models, receipt, end, old, common):
    arm = root / role
    arm.mkdir(mode=0o700)
    cache = models / "coreml_cache"
    guard(not os.path.lexists(cache), "coreml_cache_not_cold")
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("ORT_", "DYLD_", "GIGASTT_"))}
    env |= {"GIGASTT_COREML_BASELINE_ROLE": role, "GIGASTT_COREML_BASELINE_MODELS": str(models),
            "GIGASTT_COREML_BASELINE_FIXTURE": str(old.ROOT / old.FIXTURE),
            "GIGASTT_COREML_BASELINE_OUT": str(arm), "GIGASTT_OFFLINE": "1", "RUST_LOG": "info"}
    result = {"cold_cache": True}
    receipt["arms"][role] = result
    timeout = min(120, old.remaining(end))
    with (arm / "probe.log").open("xb") as stream:
        receipt["arm_launch_attempts"].append(role)
        common.record_summary(root, receipt)
        try:
            status = subprocess.run(
                [binary, "coreml_baseline_probe::test_explicit_coreml_baseline",
                 "--exact", "--ignored", "--nocapture", "--test-threads=1"],
                env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            raise Inconclusive("arm_timeout") from None
    if os.path.lexists(cache):
        guard(cache.is_dir() and not cache.is_symlink(), "coreml_cache_invalid")
        cache.rename(arm / "generated-coreml-cache")
    log = arm / "probe.log"
    guard(log.stat().st_size <= 8 * 1024**2, "arm_log_size")
    text = log.read_text(errors="replace")
    stages = re.findall(r"^probe:stage (\w+)$", text, re.MULTILINE)
    result["exit"] = status
    result["phase"] = stages[-1] if stages and tuple(stages) == PHASES[:len(stages)] else None
    info = re.findall(r"^probe:native (.+)$", text, re.MULTILINE)
    guard(len(info) == 1 and all(pin in info[0] for pin in NATIVE), "native_runtime_identity")
    result["native_commit"] = "da9b5e3"
    result["fallback_detected"] = bool(FALLBACK.search(text))
    guard(not result["fallback_detected"], "whole_session_cpu_fallback")
    profiles = list(arm.glob("encoder*.json"))
    if len(profiles) == 1 and profiles[0].stat().st_size <= 32 * 1024**2:
        result["encoder_profile_sha256"] = common.digest(profiles[0])
    guard("encoder_profile_sha256" in result and text.splitlines().count("probe:profile-complete") == 1,
          "encoder_profile_missing_or_incomplete")
    events = json.loads(profiles[0].read_bytes())
    guard(isinstance(events, list) and len(events) <= 32768 and all(isinstance(event, dict) for event in events),
          "encoder_profile_invalid")
    try:
        ordered, counts = common.assignment_digest(arm / "assignments.json")
    except (OSError, ValueError):
        raise Inconclusive("encoder_assignment_witness_invalid") from None
    result |= {"ordered_assignments_sha256": ordered, "coreml_groups": counts[COREML], "cpu_groups": counts[CPU]}
    if role == "coreml":
        guard(counts[COREML] > 0, "coreml_placement_missing")
        if status != 0:
            guard(status == 101 and result["phase"] in PHASES[1:], "unexpected_coreml_exit")
            result["native_failure"] = typed_native_failure(events, text, old, common)
            return
    else:
        guard(counts[COREML] == 0 and counts[CPU] > 0, "cpu_placement_mismatch")
    guard(status == 0 and result["phase"] == PHASES[-1]
          and re.findall(r"^probe:success (coreml|cpu)$", text, re.MULTILINE) == [role]
          and re.findall(r"^probe:text (.*)$", text, re.MULTILINE) == [TEXT], "transcript_or_provider_mismatch")
    result["text_sha256"] = hashlib.sha256(TEXT.encode()).hexdigest()
    result["execution_provider"] = role
    result["profile_phases"] = phase_evidence(events, text, COREML if role == "coreml" else CPU, old.FAILURE, common)

def run(source, root, protoc, receipt, common):
    common.phase(root, receipt, "source_preflight")
    macos = platform.mac_ver()[0]
    guard(platform.system() == "Darwin" and platform.machine() == "arm64"
          and re.fullmatch(r"15(?:\.[0-9]{1,3}){1,2}", macos) is not None, "macos_15_arm64_required")
    receipt["macos_version"] = macos
    models = common.historical_model_directory(root)
    receipt["historical_encoder_path_sha256"] = hashlib.sha256(
        os.fsencode(models / "v3_rnnt_encoder_int8.onnx")).hexdigest()
    guard(shutil.disk_usage(root).free >= 8 * 1024**3, "prebuild_disk")
    old = common.load_module("probe-bootstrap")
    old.ROOT = source
    old.ORT_ARCHIVE_SHA = ARCHIVE
    old.ORT_PACKAGE_ID = "registry+https://github.com/rust-lang/crates.io-index#ort-sys@2.0.0-rc.13"
    old.PUBLIC_KEY = KIT.parents[1] / "models/gigastt-release-minisign.pub"
    guard(old.git("rev-parse", "HEAD") == SOURCE and old.git("write-tree") == TREE
          and not old.git("diff", "--name-only")
          and not old.git("ls-files", "--others", "--exclude-standard"), "source_tree_modified")
    guard(common.digest(source / "Cargo.lock") == LOCK and common.digest(source / old.FIXTURE) == old.FIXTURE_SHA
          and common.digest(old.PUBLIC_KEY) == old.PUBLIC_KEY_SHA, "locked_input_identity")
    end = time.monotonic() + 25 * 60
    common.phase(root, receipt, "toolchain_preflight")
    os.environ["RUSTUP_TOOLCHAIN"] = RUST_TOOLCHAIN
    rustc = subprocess.check_output(["rustc", "-vV"], cwd=source, text=True, timeout=15).splitlines()
    guard(rustc[0] == RUST_VERSION and f"commit-hash: {RUST_COMMIT}" in rustc
          and "host: aarch64-apple-darwin" in rustc, "rustc_identity")
    receipt["rustc_commit"] = RUST_COMMIT
    executable, receipt["protoc"] = common.protoc_identity(protoc)
    sdk = subprocess.check_output(["xcrun", "--sdk", "macosx", "--show-sdk-version"], text=True, timeout=15).strip()
    guard(re.fullmatch(r"15(?:\.[0-9]+){0,2}", sdk) is not None, "unexpected_macos_sdk")
    receipt["macos_sdk"] = sdk
    clang = subprocess.check_output(["xcrun", "--sdk", "macosx", "--find", "clang"], text=True, timeout=15).strip()
    clang_lib = clang_runtime(clang)
    os.environ["CC"] = clang
    old.cargo_native_attestation = lambda logs, cargo, path: static_link_attestation(logs, cargo, path, clang_lib)

    common.phase(root, receipt, "exact_static_binary_compile")
    try:
        binary, native = old.compile_probe(root, end, executable)
    except old.CompileFailure as error:
        raise Inconclusive(error.code) from None
    guard(native["native_library_sha256"] == LIBRARY, "native_static_archive_identity")
    receipt["native_build"] = native
    receipt["identity"] = {
        "source": SOURCE, "overlay_tree": TREE, "lock": LOCK, "fixture": old.FIXTURE_SHA,
        "public_key": old.PUBLIC_KEY_SHA, "binary": common.digest(binary),
        "pack": common.json_digest([(name, digest) for name, (_, digest) in old.MODELS.items()]),
    }

    common.phase(root, receipt, "signed_model_preflight")
    guard(shutil.disk_usage(root).free >= 4 * 1024**3, "model_disk")
    try:
        models.parent.mkdir(mode=0o700)
        models.mkdir(mode=0o700)
        for name, expected in old.MODELS.items():
            old.fetch_model(models, name, expected, end)
            receipt["model_files_verified"] += 1
            common.record_summary(root, receipt)
    except (ValueError, OSError, subprocess.SubprocessError):
        raise Inconclusive("signed_model_acquisition") from None
    try:
        for role in ("coreml", "cpu"):
            common.phase(root, receipt, role + "_arm")
            run_arm(role, binary, root, models, receipt, end, old, common)
        result = receipt["arms"]["coreml"]
        receipt["class"] = DECISIVE[1] if "native_failure" in result else DECISIVE[0]
    finally:
        guard(all(common.digest(models / name) == sha for name, (_, sha) in old.MODELS.items()), "model_identity_after_arms")
        common.record_summary(root, receipt)

def synthetic_profile(provider):
    rows = []
    for start in (5, 25):
        rows += [
            {"cat": "Session", "ph": "X", "name": "model_run", "ts": start, "dur": 7},
            {"cat": "Node", "ph": "X", "name": f"{provider}_valid_kernel_time", "ts": start + 1, "dur": 2,
             "args": {"provider": provider, "input_type_shape": [{"float": [1, 2]}],
                      "output_type_shape": [{"float": [1, 3]}]}},
        ]
    return rows

class Controls(unittest.TestCase):
    def test_actual_file_and_warmup_witnesses(self):
        common = common_helpers()
        fences = "probe:encoder-run warmup\nprobe:encoder-run file\n"
        for provider in (COREML, CPU):
            events = synthetic_profile(provider)
            receipt = phase_evidence(events, fences, provider, f"{provider}_valid", common)
            self.assertEqual(receipt["warmup"]["typed_kernel_count"], 1)
            self.assertEqual(receipt["file"]["typed_kernel_count"], 1)
            self.assertEqual(len(receipt["file"]["historical_target_io"]), 1)
            events[-1]["args"]["output_type_shape"] = []
            with self.assertRaisesRegex(Inconclusive, "file_typed_kernel_missing"):
                phase_evidence(events, fences, provider, "unused", common)

    def test_rejects_false_file_witness_and_wrong_provider(self):
        common = common_helpers()
        events = synthetic_profile(COREML)
        with self.assertRaisesRegex(Inconclusive, "encoder_run_phase_count"):
            phase_evidence(events, "probe:encoder-run warmup\n", COREML, "unused", common)
        fences = "probe:encoder-run warmup\nprobe:encoder-run file\n"
        with self.assertRaisesRegex(Inconclusive, "cpu_accelerator_kernel"):
            phase_evidence(events, fences, CPU, "unused", common)
        with self.assertRaisesRegex(Inconclusive, "encoder_phase_order"):
            phase_evidence(events, "probe:encoder-run file\nprobe:encoder-run warmup\n", COREML, "unused", common)
        events[-1]["ts"] = 22
        with self.assertRaisesRegex(Inconclusive, "file_typed_kernel_missing"):
            phase_evidence(events, fences, COREML, "unused", common)

    def test_native_link_allows_only_the_selected_clang_search(self):
        directory = "/clang/lib/darwin"
        native = Path("/cache/ort")
        searches = [directory, f"native={native}"]
        libraries = ["c++", "framework=Foundation", "framework=CoreML", "clang_rt.osx", "static=onnxruntime"]
        lines = [f"[ort-sys 2.0.0-rc.13] cargo:rustc-link-{kind}={value}"
                 for kind, values in (("search", searches), ("lib", libraries)) for value in values]
        cargo = {"linked_paths": ["all=" + directory, searches[1]], "linked_libs": libraries}
        self.assertEqual(len(static_link_attestation(lines, cargo, native, directory)), 64)
        with self.assertRaisesRegex(Inconclusive, "rc13_tagged_link_paths"):
            static_link_attestation(lines, cargo, native, "/arbitrary")
        cargo["linked_libs"] = libraries + ["onnxruntime"]
        with self.assertRaisesRegex(Inconclusive, "rc13_link_libraries"):
            static_link_attestation(lines, cargo, native, directory)

if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        unittest.main(argv=sys.argv[:1])
    else:
        parser = ArgumentParser(description=__doc__)
        parser.add_argument("--protoc", type=Path, required=True)
        parser.add_argument("--source", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args()
        args.output.mkdir(mode=0o700)
        root = args.output.resolve()
        receipt = {"mode": "ort_128_baseline", "class": "INCOMPLETE_DIAGNOSTIC", "arms": {},
                   "arm_launch_attempts": [], "model_files_verified": 0}
        common = common_helpers()
        try:
            run(args.source.resolve(), root, args.protoc, receipt, common)
        except (ValueError, TypeError, OSError, subprocess.SubprocessError) as error:
            receipt["class"] = "INCONCLUSIVE_ORT_128_BASELINE"
            if isinstance(error, (Inconclusive, common.ProtocFailure, common.WitnessFailure)):
                receipt["failure_code"] = str(error)
            common.record_summary(root, receipt)
        if receipt["class"] not in DECISIVE:
            sys.exit(1)
