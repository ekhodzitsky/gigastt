"""Run the exact CoreML build preflight or bounded specialization diagnostic."""
from argparse import ArgumentParser
import contextlib
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

KIT = Path(__file__).resolve().parent
TREE = "1bd32987a19e16be9d798df986f81de6d6d8859b"
BASE = "978256762fb043c933ed63f14ea3be9c22d1de57"
HISTORICAL_MODEL_DIR = Path("/Users/runner/.gigastt/models")
EXACT = {
    "probe-bootstrap.py": "fc47225375fa8c23fc8de46db717a73d234666af50f70bcf340e02b4f3856dda",
    "coreml-specialization-readback.m": "f3798a235b922c69ea51a13a802bc318d1d1a710f939dbdc2d267c3397a058ea",
    "specialization-receipt.py": "531662a5b0d44605c6864bfad30e6f707dc9222a6bbdd65d09f6f44fb61d0939",
}
MODES = {"stock": "FastPrediction", "default": "Default", "ort-cpu": None}
LABEL = re.compile(r"^probe:effective-specialization (\w+) (\w+)$", re.MULTILINE)
TYPE = re.compile(r"^[A-Za-z0-9_]{1,24}$")
PROTOC_VERSION = re.compile(
    r"libprotoc ([0-9]{1,4}(?:\.[0-9]{1,4}){1,2}(?:-(?:rc|beta)[0-9]{1,4})?)"
)
DECISIVE_RESULTS = {
    "DEFAULT_CANDIDATE_ON_MATCHED_COREML_EXECUTION",
    "DEFAULT_NOT_SUFFICIENT_ON_MATCHED_ARM",
}

def require(condition, failure):
    if not condition:
        raise ValueError(failure)

class WitnessFailure(ValueError):
    pass

def require_witness(condition, failure):
    if not condition:
        raise WitnessFailure(failure)

def historical_model_directory(proof):
    # ORT incorporates the encoder's lexical model path in the fused-node ID.
    # Use the same clean default path as the original hosted smoke.
    home = HISTORICAL_MODEL_DIR.parents[1]
    require_witness(os.environ.get("GITHUB_ACTIONS") == "true" and os.environ.get("HOME") == str(home)
                    and home.is_dir() and home.resolve() == home, "historical_model_home_mismatch")
    require_witness(not os.path.lexists(HISTORICAL_MODEL_DIR.parent), "historical_model_root_exists")
    require_witness(home.stat().st_dev == proof.stat().st_dev, "historical_model_cache_move_unavailable")
    return HISTORICAL_MODEL_DIR

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def json_digest(value):
    raw = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()

def load_module(name):
    path = KIT / (name + ".py")
    require(path.is_file() and not path.is_symlink(), "missing pinned diagnostic source file")
    require(digest(path) == EXACT[path.name], "diagnostic source hash differs")
    spec = spec_from_file_location(name, path)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

class ProtocFailure(ValueError):
    pass

def protoc_identity(executable):
    try:
        if not executable.is_absolute():
            raise ProtocFailure("protoc_discovery_failed")
        resolved = executable.resolve(strict=True)
        if not resolved.is_file():
            raise ProtocFailure("protoc_discovery_failed")
    except (OSError, RuntimeError):
        raise ProtocFailure("protoc_discovery_failed") from None
    try:
        result = subprocess.run([resolved, "--version"], check=True, capture_output=True,
                                encoding="ascii", errors="replace", timeout=10)
    except (OSError, subprocess.SubprocessError):
        raise ProtocFailure("protoc_exec_failed") from None
    version = PROTOC_VERSION.fullmatch(result.stdout.strip())
    if version is None:
        raise ProtocFailure("protoc_version_invalid")
    return resolved, {"provider": "homebrew", "version": version[1]}

def shape_digest(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return None
    if not isinstance(value, list) or not 0 < len(value) <= 4096:
        return None
    for entry in value:
        if not isinstance(entry, dict) or len(entry) != 1:
            return None
        dtype, dims = next(iter(entry.items()))
        if not isinstance(dtype, str) or not TYPE.fullmatch(dtype) or not isinstance(dims, list):
            return None
        if len(dims) > 16 or not all(type(d) is int and 0 <= d < 2**63 for d in dims):
            return None
    return json_digest(value)

def time_bounds(event):
    start, duration = event.get("ts"), event.get("dur")
    if not all(type(value) in (int, float) and 0 <= value <= 3600 * 10**6
               for value in (start, duration)):
        return None
    return start, start + duration

def target_event(profile, target, failed_warmup_only=False):
    if not isinstance(profile, list) or not all(isinstance(event, dict) for event in profile):
        return None
    phases = [bounds for event in profile
              if event.get("cat") == "Session" and event.get("ph") == "X"
              and event.get("name") in ("model_run", "SequentialExecutor::Execute")
              and (bounds := time_bounds(event)) is not None]
    target_entries = [event for event in profile
                      if event.get("cat") == "Node" and event.get("ph") == "X"
                      and event.get("name") == target + "_kernel_time"
                      and time_bounds(event) is not None]
    if phases:
        first_start, first_end = min(phases, key=lambda bounds: (bounds[0], -bounds[1]))
        target_entries = [event for event in target_entries
                          if first_start <= event["ts"] and event["ts"] + event["dur"] <= first_end]
    elif not failed_warmup_only or len(target_entries) != 1:
        # A matching typed warmup failure returns before transcription, so its
        # sole exact kernel event remains attributable even if ORT aborted
        # before emitting the enclosing Session event.
        return None
    if not target_entries:
        return None
    args = min(target_entries, key=lambda event: event["ts"]).get("args", {})
    if not isinstance(args, dict):
        return None
    return {"node": target, "provider": args.get("provider"),
            "input_types_shapes": shape_digest(args.get("input_type_shape")),
            "output_types_shapes": shape_digest(args.get("output_type_shape"))}

def validate_readback(logs, expected):
    begin, end = "probe:encoder-load-begin", "probe:encoder-load-end"
    require(logs.splitlines().count(begin) == logs.splitlines().count(end) == 1,
            "missing or duplicate encoder CoreML load boundary")
    prefix, rest = logs.split(begin + "\n", 1)
    scoped, suffix = rest.split(end + "\n", 1)
    values, others = LABEL.findall(scoped), LABEL.findall(prefix + "\n" + suffix)
    if expected is None:
        require(not values and not others, "ORT CPU control unexpectedly loaded CoreML")
    else:
        require(values and set(values) == {(expected, "CPUAndNeuralEngine")},
                "effective encoder configuration differs or observer failed")
        require(set(others) <= {("FastPrediction", "CPUAndNeuralEngine")},
                "another session diverged from the stock options")

def assignment_digest(path):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 32 * 1024**2,
            "missing or over-limit ordered assignment snapshot")
    groups = json.loads(path.read_bytes())
    require(isinstance(groups, list) and 0 < len(groups) <= 32768, "invalid partition metadata")
    counts = {"CPUExecutionProvider": 0, "CoreMLExecutionProvider": 0}
    node_count = 0
    for group in groups:
        require(isinstance(group, list) and len(group) == 2, "invalid partition")
        provider, nodes = group
        require(isinstance(provider, str) and provider in counts
                and isinstance(nodes, list) and nodes, "invalid assigned provider or empty partition")
        node_count += len(nodes)
        require(node_count <= 32768, "assignment budget exceeded")
        require(all(isinstance(node, list) and len(node) == 3 and
                    all(isinstance(label, str) and len(label.encode()) <= 512 for label in node)
                    for node in nodes), "invalid assignment node")
        counts[provider] += 1
    return json_digest(groups), counts

def run_arm(binary, observer, out, models, role, identity, old, judge, ends, summary):
    arm = out / role
    arm.mkdir(mode=0o700)
    cache = models / "coreml_cache"
    require_witness(not cache.exists(), "arm_cache_not_cold")
    env = {name: value for name, value in os.environ.items()
           if not name.startswith(("ORT_", "DYLD_", "GIGASTT_"))}
    env |= {"GIGASTT_COREML_DIAGNOSTIC_MODE": role,
            "GIGASTT_COREML_DIAGNOSTIC_MODELS": str(models),
            "GIGASTT_COREML_DIAGNOSTIC_FIXTURE": str(old.ROOT / old.FIXTURE),
            "GIGASTT_COREML_DIAGNOSTIC_OUT": str(arm), "GIGASTT_OFFLINE": "1", "RUST_LOG": "info"}
    if observer is not None:
        env["GIGASTT_COREML_DIAGNOSTIC_READBACK"] = str(observer)
    logfile = arm / "probe.log"
    timeout = min(120, old.remaining(ends))
    try:
        with logfile.open("xb") as stream:
            summary["arm_launch_attempts"].append(role)
            record_summary(out, summary)
            status = subprocess.run(
                [binary, "coreml_specialization_probe::test_explicit_coreml_specialization_probe",
                 "--exact", "--ignored", "--nocapture", "--test-threads=1"],
                env=env, stdout=stream, stderr=subprocess.STDOUT,
                timeout=timeout,
            ).returncode
    except subprocess.TimeoutExpired:
        raise WitnessFailure("arm_execution_timeout") from None
    if cache.exists():
        require_witness(cache.is_dir() and not cache.is_symlink(), "arm_cache_invalid")
        cache.rename(arm / "generated-coreml_cache")
    require_witness(logfile.stat().st_size <= 8 * 1024**2, "arm_log_size_exceeded")
    logs = logfile.read_text(errors="replace")
    profiles = sorted(arm.glob("encoder*.json"))
    require_witness(len(profiles) == 1 and profiles[0].stat().st_size <= 32 * 1024**2 and
                    logs.count("probe:profile-complete") == 1, "encoder_profile_missing_or_incomplete")
    try:
        events = json.loads(profiles[0].read_bytes())
        details = old.failure_detail(status, logs, len(profiles), False)
        parsed = old.summarize_arm(status, logs, events)
    except (AttributeError, TypeError, ValueError):
        raise WitnessFailure("encoder_profile_invalid") from None
    # Observer stdout contains only closed enum names. Confirm independently that
    # each observed native load uses the expected hint and compute policy.
    expected = MODES[role]
    try:
        validate_readback(logs, expected)
    except ValueError:
        raise WitnessFailure("observer_readback_invalid") from None
    require_witness(parsed["native_ort_pinned"] and not parsed["model_fallback"],
                    "ort_identity_invalid_or_fallback")
    try:
        ordered, counts = assignment_digest(arm / "assignments.json")
    except (ValueError, OSError):
        raise WitnessFailure("ordered_assignments_invalid") from None
    if expected is None:
        require_witness(parsed["cpu_execution_witness_count"] > 0, "cpu_execution_witness_missing")
    typed = details.get("native_error_witness") or {}
    failed_warmup_only = (status == 101 and details.get("phase") == "engine_warmup"
                          and typed.get("node") == "historical" and typed.get("apple_error_code") == -1)
    return identity | {
        "assignment_api": 24, "cold_cache": True, "native_commit": "402979a",
        "ordered_assignments": ordered, "coreml_count": counts["CoreMLExecutionProvider"],
        "cpu_count": counts["CPUExecutionProvider"], "specialization_readback": expected,
        "options": judge.EXACT_OPTIONS if expected is not None else None,
        "target_event": target_event(events, judge.TARGET, failed_warmup_only), "text_sha256": parsed["text_sha256"],
        "execution_provider": details.get("engine_provider"), "fallback_detected": parsed["model_fallback"],
        "exit": status, "error_apple_code": typed.get("apple_error_code"),
        "failure_stage": details.get("phase"),
        "error_node": judge.TARGET if typed.get("node") == "historical" else None,
        "profile_sha256": digest(profiles[0]), "observer_sha256": digest(observer) if observer else None,
    }

class DryRunTests(unittest.TestCase):
    def test_build_only_writes_success_and_never_reaches_model_stage(self):
        old = Mock()
        summary = {"class": "INCOMPLETE_DIAGNOSTIC", "arms": {}, "mode": "compile_only"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch(f"{__name__}.prepare_probe", return_value=(None, None, old, None, {})):
                run_compile_only(Path("unused"), root, summary, Path("/formula/bin/protoc"))
            receipt = json.loads((root / "sanitized-receipt.json").read_text())
            self.assertEqual(receipt["class"], "COMPILE_ONLY_PASS")
            self.assertEqual(receipt["last_stage"], "compile_only_complete")
            self.assertEqual(receipt["arms"], {})
            self.assertFalse((root / "models").exists())
            old.fetch_model.assert_not_called()

    def test_build_only_does_not_publish_success_on_failed_build(self):
        summary = {"class": "INCOMPLETE_DIAGNOSTIC", "arms": {}, "mode": "compile_only"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch(f"{__name__}.prepare_probe", side_effect=ValueError("failed build")):
                with self.assertRaisesRegex(ValueError, "failed build"):
                    run_compile_only(Path("unused"), root, summary, Path("/formula/bin/protoc"))
            self.assertEqual(summary["class"], "INCOMPLETE_DIAGNOSTIC")
            self.assertFalse((root / "sanitized-receipt.json").exists())

    def test_specialization_stops_at_missing_stock_witness(self):
        judge = load_module("specialization-receipt")
        old = Mock(MODELS={})
        stock = judge.synthetic()["stock"] | {"target_event": None}
        summary = {"class": "INCOMPLETE_DIAGNOSTIC", "arms": {}, "mode": "specialization", "identity": {}}
        prepared = (Path("binary"), Path("observer"), old, judge, 0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with (patch(f"{__name__}.historical_model_directory", return_value=root / ".gigastt/models"),
                  patch(f"{__name__}.prepare_probe", return_value=prepared),
                  patch(f"{__name__}.run_arm", return_value=stock) as arm):
                run(Path("unused"), root, summary, Path("/formula/bin/protoc"))
            receipt = json.loads((root / "sanitized-receipt.json").read_text())
        self.assertEqual(receipt["class"], "INCONCLUSIVE_STOCK_ADMISSION")
        self.assertEqual(receipt["failure_code"], "stock_target_input_witness_invalid")
        self.assertEqual(set(receipt["arms"]), {"stock"})
        self.assertEqual(arm.call_count, 1)

    def test_missing_profile_retains_arm_attempt_and_safe_failure_code(self):
        old = Mock(ROOT=Path("source"), FIXTURE="fixture.wav", remaining=Mock(return_value=120))
        summary = {"arm_launch_attempts": []}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("subprocess.run", return_value=Mock(returncode=101)):
                with self.assertRaisesRegex(WitnessFailure, "^encoder_profile_missing_or_incomplete$"):
                    run_arm(Path("binary"), None, root, root / "models", "stock", {}, old, None, 0, summary)
            receipt = json.loads((root / "sanitized-receipt.json").read_text())
        self.assertEqual(receipt["arm_launch_attempts"], ["stock"])

    def test_historical_model_directory_rejects_existing_or_nonhosted_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory).resolve()
            models = home / ".gigastt/models"
            with (patch(f"{__name__}.HISTORICAL_MODEL_DIR", models),
                  patch.dict(os.environ, {"GITHUB_ACTIONS": "true", "HOME": str(home)})):
                self.assertEqual(historical_model_directory(home), models)
                self.assertFalse(models.parent.exists())
                models.parent.symlink_to(home / "missing")
                with self.assertRaisesRegex(WitnessFailure, "^historical_model_root_exists$"):
                    historical_model_directory(home)
                with patch.dict(os.environ, {"GITHUB_ACTIONS": "false"}):
                    with self.assertRaisesRegex(WitnessFailure, "^historical_model_home_mismatch$"):
                        historical_model_directory(home)

    def test_compile_failure_categories_are_bounded(self):
        old = load_module("probe-bootstrap")
        examples = (
            (b"Could not find `protoc`. Set the PROTOC environment variable.", "cargo_protoc_missing"),
            (b"error: failed to parse manifest at `/private/path`", "cargo_manifest_rejected"),
            (b"error: linking with `cc` failed: exit status: 1", "cargo_link_failed"),
            (b"error: unexpected cause at /private/path", "cargo_build_failed"),
        )
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "build.jsonl"
            for message, code in examples:
                log.write_bytes(message)
                self.assertEqual(old.build_failure_code(log), code)
            log.write_bytes(examples[0][0] + b"\n" + b"x" * (256 * 1024))
            self.assertEqual(old.build_failure_code(log), "cargo_build_failed")

    def test_protoc_uses_explicit_executable_without_emitting_its_path(self):
        with tempfile.TemporaryDirectory() as directory:
            compiler = Path(directory) / "protoc-36.2"
            compiler.touch()
            selected = Path(directory) / "protoc"
            selected.symlink_to(compiler)
            with patch("subprocess.run", return_value=Mock(stdout="libprotoc 36.2\n")) as process:
                binary, receipt = protoc_identity(selected)
            self.assertEqual(binary, compiler.resolve())
            self.assertEqual(process.call_args.args[0], [binary, "--version"])
            self.assertEqual(receipt, {"provider": "homebrew", "version": "36.2"})

    def test_protoc_rejects_invalid_discovery_execution_and_version(self):
        with tempfile.TemporaryDirectory() as directory:
            compiler = Path(directory) / "protoc"
            with self.assertRaisesRegex(ProtocFailure, "^protoc_discovery_failed$"):
                protoc_identity(Path("protoc"))
            with self.assertRaisesRegex(ProtocFailure, "^protoc_discovery_failed$"):
                protoc_identity(compiler)
            compiler.touch()
            failed = subprocess.CalledProcessError(1, [compiler, "--version"])
            with patch("subprocess.run", side_effect=failed):
                with self.assertRaisesRegex(ProtocFailure, "^protoc_exec_failed$"):
                    protoc_identity(compiler)
            with patch("subprocess.run", return_value=Mock(stdout="libprotoc 36.2 /private/path")):
                with self.assertRaisesRegex(ProtocFailure, "^protoc_version_invalid$"):
                    protoc_identity(compiler)

    def test_profile_selects_exact_first_target(self):
        judge = load_module("specialization-receipt")
        event = {"name": judge.TARGET + "_kernel_time", "cat": "Node", "ph": "X", "ts": 1, "dur": 1,
                 "args": {"provider": "CoreMLExecutionProvider",
                          "input_type_shape": '[{"float":[1,2,80]}]', "output_type_shape": []}}
        warmup = {"cat": "Session", "ph": "X", "name": "model_run", "ts": 0, "dur": 3}
        recovered = target_event([warmup, dict(event, cat="Session"), event], judge.TARGET)
        self.assertEqual(recovered["input_types_shapes"], json_digest([{"float": [1,2,80]}]))
        self.assertIsNone(recovered["output_types_shapes"])
        self.assertIsNone(target_event([warmup, dict(event, name="other")], judge.TARGET))
        self.assertIsNone(target_event([warmup, dict(event, ts=10)], judge.TARGET))
        self.assertIsNone(target_event([event], judge.TARGET))
        self.assertEqual(target_event([event], judge.TARGET, failed_warmup_only=True), recovered)
        self.assertIsNone(target_event([event, event], judge.TARGET, failed_warmup_only=True))

    def test_head_event_cannot_satisfy_encoder(self):
        begin, end = "probe:encoder-load-begin", "probe:encoder-load-end"
        fast = "probe:effective-specialization FastPrediction CPUAndNeuralEngine"
        alt = "probe:effective-specialization Default CPUAndNeuralEngine"
        validate_readback("\n".join((begin, alt, end, fast, "")), "Default")
        with self.assertRaisesRegex(ValueError, "effective encoder"):
            validate_readback("\n".join((begin, end, alt, "")), "Default")
        with self.assertRaisesRegex(ValueError, "another session"):
            validate_readback("\n".join((begin, alt, end, alt, "")), "Default")

    def test_shape_receipt_rejects_empty_or_invalid(self):
        for shape in ([], "broken", [{"float": [-1]}], [{"float": [True]}], [{"float": [1], "int": [8]}]):
            self.assertIsNone(shape_digest(shape))
        self.assertTrue(shape_digest([{"float": []}]))

def record_summary(root, summary):
    path = root / "sanitized-receipt.json"
    temporary = root / "sanitized-receipt.next"
    with temporary.open("x") as output:
        json.dump(summary, output, sort_keys=True, allow_nan=False)
        output.write("\n")
    temporary.replace(path)

def phase(root, summary, stage):
    summary["last_stage"] = stage
    record_summary(root, summary)

def prepare_probe(source, root, summary, protoc):
    phase(root, summary, "exact_host_and_source_preflight")
    require(platform.system() == "Darwin" and platform.machine() == "arm64"
            and platform.mac_ver()[0].split(".")[0] == "15", "draft only permits macOS 15 ARM64")
    require(shutil.disk_usage(root).free >= 8 * 1024**3, "insufficient free diagnostic disk")
    old = load_module("probe-bootstrap")
    judge = load_module("specialization-receipt")
    old.ROOT = source
    require(old.git("rev-parse", "HEAD") == BASE and old.git("write-tree") == TREE
            and not old.git("diff", "--name-only")
            and not old.git("ls-files", "--others", "--exclude-standard"), "private staged source differs")
    require(digest(source / old.FIXTURE) == old.FIXTURE_SHA
            and digest(source / old.PUBLIC_KEY) == old.PUBLIC_KEY_SHA, "model trust inputs changed")
    os.environ["RUSTUP_TOOLCHAIN"] = "1.100.1-aarch64-apple-darwin"
    rustc = subprocess.check_output(["rustc", "-vV"], cwd=source, text=True).splitlines()
    require(rustc[0] == old.RUSTC_VERSION and f"commit-hash: {old.RUSTC_COMMIT}" in rustc
            and "host: aarch64-apple-darwin" in rustc, "exact pinned compiler unavailable")
    summary["rustc_commit"] = old.RUSTC_COMMIT
    phase(root, summary, "protobuf_toolchain_preflight")
    try:
        executable, summary["protoc"] = protoc_identity(protoc)
    except ProtocFailure as error:
        summary["failure_code"] = str(error)
        raise
    end = time.monotonic() + 25 * 60
    phase(root, summary, "macos_sdk_observer_compile")
    sdk = subprocess.check_output(["xcrun", "--sdk", "macosx", "--show-sdk-version"],
                                  text=True, timeout=15).strip()
    require(re.fullmatch(r"[0-9]+(?:\.[0-9]+){0,2}", sdk) is not None and int(sdk.split(".")[0]) >= 15,
            "macOS SDK with specialization API is required")
    summary["macos_sdk"] = sdk
    observer_source = KIT / "coreml-specialization-readback.m"
    require(digest(observer_source) == EXACT[observer_source.name], "observer source differs")
    observer = root / "observer.dylib"
    subprocess.run(["xcrun", "--sdk", "macosx", "clang", "-std=c17", "-fobjc-arc", "-dynamiclib",
                    "-mmacosx-version-min=15.0", "-Wall", "-Wextra", "-Werror", "-framework", "Foundation",
                    "-framework", "CoreML", "-o", observer, observer_source],
                   check=True, timeout=30, capture_output=True)
    observer_functions = subprocess.check_output(["nm", "-gU", observer], text=True, timeout=15)
    require(any(line.endswith(" _gigastt_coreml_specialization_readback_install")
                for line in observer_functions.splitlines()), "observer entry symbol missing")
    summary["observer_sha256"] = digest(observer)
    phase(root, summary, "exact_static_binary_compile")
    try:
        binary, native = old.compile_probe(root, end, executable)
    except old.CompileFailure as error:
        summary["failure_code"] = error.code
        raise
    if native["native_library_sha256"] != judge.PINNED_STATIC:
        summary["failure_code"] = "ort_static_identity_mismatch"
    require(native["native_library_sha256"] == judge.PINNED_STATIC, "exact linked ARM static archive differs")
    identity = {"native_archive": native["verified_vendor_archive_sha256"],
                "native_static_lib": native["native_library_sha256"], "source_tree": TREE,
                "application_binary": digest(binary), "fixture": old.FIXTURE_SHA,
                "pack": json_digest([(name, sha) for name, (_, sha) in old.MODELS.items()])}
    summary["identity"] = identity
    summary["native_build"] = {
        "build_script_link_directives_sha256": native["build_script_link_directives_sha256"],
        "static_link": native["static_link"],
        "archive_cache_initially_empty": native["archive_cache_initially_empty"],
    }
    return binary, observer, old, judge, end

def run_compile_only(source, root, summary, protoc):
    prepare_probe(source, root, summary, protoc)
    summary["class"] = "COMPILE_ONLY_PASS"
    phase(root, summary, "compile_only_complete")

def run(source, root, summary, protoc):
    summary["arm_launch_attempts"] = []
    summary["model_files_verified"] = 0
    phase(root, summary, "historical_model_path_preflight")
    models = historical_model_directory(root)
    summary["historical_encoder_path_sha256"] = hashlib.sha256(
        os.fsencode(models / "v3_rnnt_encoder_int8.onnx")).hexdigest()
    binary, observer, old, judge, end = prepare_probe(source, root, summary, protoc)
    identity = summary["identity"]
    phase(root, summary, "signed_model_preflight")
    require(shutil.disk_usage(root).free >= 4 * 1024**3, "insufficient free model/run disk")
    try:
        models.parent.mkdir(mode=0o700)
        models.mkdir(mode=0o700)
    except OSError:
        raise WitnessFailure("historical_model_directory_creation_failed") from None
    try:
        for name, expected in old.MODELS.items():
            old.fetch_model(models, name, expected, end)
            summary["model_files_verified"] += 1
            record_summary(root, summary)
    except (ValueError, OSError, subprocess.SubprocessError):
        raise WitnessFailure("signed_model_acquisition_failed") from None
    roles = summary["arms"]
    try:
        phase(root, summary, "stock_warmup")
        roles["stock"] = run_arm(binary, observer, root, models, "stock", identity, old, judge, end, summary)
        stock = roles["stock"]
        stock_failure_matches = (stock["exit"] == 101 and stock["error_node"] == judge.TARGET
                                 and stock["error_apple_code"] == -1 and stock["failure_stage"] == "engine_warmup"
                                 and stock["coreml_count"] > 0)
        stock_target = stock["target_event"]
        stock_input_matches = (stock_target and stock_target["provider"] == "CoreMLExecutionProvider"
                               and stock_target["input_types_shapes"])
        if not stock_failure_matches or not stock_input_matches:
            summary["class"] = "INCONCLUSIVE_STOCK_ADMISSION"
            summary["failure_code"] = ("stock_target_input_witness_invalid" if stock_failure_matches
                                       else "stock_historical_failure_mismatch")
            return summary
        phase(root, summary, "default_warmup_and_transcribe")
        roles["default"] = run_arm(binary, observer, root, models, "default", identity, old, judge, end, summary)
        alternate = roles["default"]
        assignments_match = stock["ordered_assignments"] == alternate["ordered_assignments"]
        alternate_target = alternate["target_event"]
        alternate_input_matches = (alternate_target and alternate_target["provider"] == "CoreMLExecutionProvider"
                                   and stock_target["input_types_shapes"] == alternate_target["input_types_shapes"])
        if not assignments_match or not alternate_input_matches:
            summary["class"] = "INCONCLUSIVE_TREATMENT_MATCH"
            summary["failure_code"] = ("alternate_target_input_witness_invalid" if assignments_match
                                       else "alternate_ordered_assignments_changed")
            return summary
        phase(root, summary, "ort_cpu_control")
        roles["ort-cpu"] = run_arm(binary, None, root, models, "ort-cpu", identity, old, judge, end, summary)
        summary["class"] = judge.classify(roles)
        return summary
    finally:
        require_witness(all(digest(models / name) == sha for name, (_, sha) in old.MODELS.items()),
                        "signed_model_identity_changed")
        record_summary(root, summary)

if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--self-test"]:
        unittest.main(argv=sys.argv[:1])
    else:
        parser = ArgumentParser(description=__doc__)
        modes = parser.add_mutually_exclusive_group(required=True)
        modes.add_argument("--compile-only", action="store_true")
        modes.add_argument("--run-specialization", action="store_true")
        parser.add_argument("--protoc", type=Path, required=True)
        parser.add_argument("--private-source", type=Path, required=True)
        parser.add_argument("--fresh-private-output", type=Path, required=True)
        args = parser.parse_args()
        with contextlib.suppress(FileExistsError):
            args.fresh_private_output.mkdir(mode=0o700)
        require(not list(args.fresh_private_output.iterdir()), "output directory must be empty")
        root = args.fresh_private_output.resolve()
        mode = "compile_only" if args.compile_only else "specialization"
        summary = {"class": "INCOMPLETE_DIAGNOSTIC", "arms": {}, "mode": mode}
        try:
            selected = run_compile_only if args.compile_only else run
            selected(args.private_source.resolve(), root, summary, args.protoc)
        except (ValueError, TypeError, OSError, subprocess.SubprocessError) as error:
            summary["class"] = "INCOMPLETE_DIAGNOSTIC"
            if isinstance(error, WitnessFailure):
                summary["failure_code"] = str(error)
            record_summary(root, summary)
            print(json.dumps(summary, sort_keys=True))
            sys.exit(1)
        print(json.dumps(summary, sort_keys=True))
        accepted = {"COMPILE_ONLY_PASS"} if args.compile_only else DECISIVE_RESULTS
        if summary["class"] not in accepted:
            sys.exit(1)
