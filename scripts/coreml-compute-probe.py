#!/usr/bin/env python3
"""Run one fixed macOS CoreML compute-unit diagnostic on pinned inputs."""

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "375d269960c1b6a2ad437b852239fbae30027980"
REF = "refs/heads/research/coreml-failure-stage-diagnostic"
RUSTC_VERSION = "rustc 1.100.1 (20ddd0171 2026-11-25)"
RUSTC_COMMIT = "20ddd01716a87c0fcf06ae4752d85a4abc15bcdf"
ORT_PACKAGE_ID = "registry+https://github.com/rust-lang/crates.io-index#ort-sys@2.0.0-rc.15"
ORT_ARCHIVE_SHA = "4033efca0e6c1606bd2ec3870d4cb19d0dba0ad0160dbfb616e66cae969ed68c"
RELEASE = "https://github.com/ekhodzitsky/gigastt/releases/download/models-v3-2026-10-09"
FIXTURE = "crates/gigastt/tests/fixtures/golos_00.wav"
PUBLIC_KEY = "models/gigastt-release-minisign.pub"
PUBLIC_KEY_SHA = "254da0c736e3f94d8ed7beec15366f10201157a368cc82aaca7806fea49c7961"
SIGNATURES = {
    "v3_rnnt_encoder_int8.onnx": "ad9b86a3570ca3d280ae52d058e25145172fa4e98f1568a90bc0c55fcab5664b",
    "v3_rnnt_decoder.onnx": "93bb31e9e26ff6714b64b09b51afcd6ab613da137e587a4d43207e3fd334d63d",
    "v3_rnnt_joint.onnx": "bf40dca5960c035675535fd37a743da13d761abc5c0e428028b7a49442f98083",
    "v3_vocab.txt": "44cadb1325704a511a4dbebaff923b94e86e574b5d6869a2fdf2f9e27b7cbc4e",
}
FIXTURE_SHA = "500d2e88a1634ee766fec46f83cb903f3a1c276b2cedb36f11db800a1c4c14d0"
MODELS = {
    "v3_rnnt_encoder_int8.onnx": (319665270, "1d5a6f580b692e38ba35ed98d0f54648808f27b0a147dc11bd8978c15dc1a18f"),
    "v3_rnnt_decoder.onnx": (3331429, "443c3b7bd42b453611618135d6b1e7d9467e5dd97c8a68501da4aa355750c0da"),
    "v3_rnnt_joint.onnx": (1440448, "fd1d02f45c2ad3d6b67cc149811ad794ab4b020ed49a0a9e2790a8619d1cddd8"),
    "v3_vocab.txt": (198, "a9143c30844d3c0bee3e9e927e4084774eb1b9eeaafc473b2c4521e4911a7c07"),
}
FAILURE = "CoreMLExecutionProvider_4690602444414826299_CoreML_4690602444414826299_4_4"
PARTITIONS = (161, 2101, 1657)
PARTITION_LOG = re.compile(r"partitions supported by CoreML: (\d+) number of nodes in the graph: (\d+) number of nodes supported by CoreML: (\d+)")
ARM_NAMES = ("cpu-and-ne", "cpu-only", "ort-cpu")
TEST = "coreml_compute_probe::test_explicit_coreml_compute_unit_probe"
FILES = (".github/workflows/ci.yml", "scripts/coreml-compute-probe.py", "scripts/coreml-compute-probe.rs")
CORE = "crates/gigastt-core/src/"
FACTORY = CORE + "runtime/ort/factory.rs"
SESSION = CORE + "runtime/ort/session.rs"
LOAD = CORE + "inference/engine/load.rs"
LIB = CORE + "lib.rs"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def replace_once(text, old, new):
    require(text.count(old) == 1, "diagnostic overlay anchor differs")
    return text.replace(old, new)


def overlay():
    factory = (ROOT / FACTORY).read_text()
    factory = replace_once(factory, '                let coreml_ep = ort::ep::CoreML::default()', '''                let units = ort::ep::coreml::ComputeUnits::CPUAndNeuralEngine;
                #[cfg(test)]
                let units = if std::env::var("GIGASTT_COREML_DIAGNOSTIC_MODE").as_deref() == Ok("cpu-only") {
                    ort::ep::coreml::ComputeUnits::CPUOnly
                } else {
                    units
                };
                let coreml_ep = ort::ep::CoreML::default()''')
    factory = replace_once(factory, ".with_compute_units(ort::ep::coreml::ComputeUnits::CPUAndNeuralEngine)", ".with_compute_units(units)")
    session = (ROOT / SESSION).read_text()
    session = replace_once(session, "        Ok(builder)\n", '''        #[cfg(all(test, feature = "coreml"))]
        if is_encoder && let Some(root) = std::env::var_os("GIGASTT_COREML_DIAGNOSTIC_OUT") {
            builder = builder
                .with_logger(Arc::new(|_, _, _, _, message| eprintln!("probe:ort {message}")))
                .map_err(|e| load_failed(model_path, e))?
                .with_log_level(ort::logging::LogLevel::Info)
                .map_err(|e| load_failed(model_path, e))?
                .with_profiling(std::path::PathBuf::from(root).join("encoder"))
                .map_err(|e| load_failed(model_path, e))?;
        }
        Ok(builder)
''')
    session = replace_once(session, "        Ok(Box::new(OrtSession {\n            session: Mutex::new(session),\n        }))", '''        Ok(Box::new(OrtSession {
            session: Mutex::new(session),
            #[cfg(all(test, feature = "coreml"))]
            diagnostic_profile: is_encoder && std::env::var_os("GIGASTT_COREML_DIAGNOSTIC_OUT").is_some(),
        }))''')
    session = replace_once(session, "                session: Mutex::new(session),\n            }));", '''                session: Mutex::new(session),
                #[cfg(all(test, feature = "coreml"))]
                diagnostic_profile: is_encoder && std::env::var_os("GIGASTT_COREML_DIAGNOSTIC_OUT").is_some(),
            }));''')
    session = replace_once(session, "    session: Mutex<Session>,\n}", '''    session: Mutex<Session>,
    #[cfg(all(test, feature = "coreml"))]
    diagnostic_profile: bool,
}

#[cfg(all(test, feature = "coreml"))]
impl Drop for OrtSession {
    fn drop(&mut self) {
        if self.diagnostic_profile {
            if let Ok(session) = self.session.get_mut() {
                match session.end_profiling() {
                    Ok(_) => eprintln!("probe:profile-complete"),
                    Err(error) => eprintln!("probe:profile-error {error}"),
                }
            }
        }
    }
}''')
    session = replace_once(session, "    pub(super) fn from_session(session: Session) -> Self {\n        Self {\n            session: Mutex::new(session),", '''    pub(super) fn from_session(session: Session) -> Self {
        Self {
            session: Mutex::new(session),
            #[cfg(all(test, feature = "coreml"))]
            diagnostic_profile: false,''')
    lib = (ROOT / LIB).read_text() + '\n#[cfg(all(test, feature = "coreml"))]\nmod coreml_compute_probe;\n'
    load = replace_once((ROOT / LOAD).read_text(), "        } else {\n            engine.warmup_one()?;",
                        """        } else {
            #[cfg(test)]
            if std::env::var_os("GIGASTT_COREML_DIAGNOSTIC_OUT").is_some() {
                eprintln!("probe:stage engine_warmup");
            }
            engine.warmup_one()?;""")
    return {FACTORY: factory, SESSION: session, LIB: lib, LOAD: load,
            CORE + "coreml_compute_probe.rs": (ROOT / "scripts/coreml-compute-probe.rs").read_text()}


def build_outputs(log):
    matches = []
    scripts = []
    for line in log:
        if not line.startswith("{"):
            continue
        message = json.loads(line)
        if (message.get("reason") == "build-script-executed"
                and message.get("package_id") == ORT_PACKAGE_ID):
            scripts.append(message)
        if (message.get("reason") == "compiler-artifact" and message.get("profile", {}).get("test")
                and message.get("target", {}).get("name") == "gigastt_core" and message.get("executable")):
            matches.append(Path(message["executable"]))
    require(len(matches) == 1, "one exact unit test binary required")
    require(len(scripts) == 1, "one exact ORT build script record required")
    return matches[0], scripts[0]


def cargo_native_attestation(capture, built, native):
    search = f"native={native}"
    static_link = "static=onnxruntime"

    def runtime_libraries(libraries):
        return [library for library in libraries if re.search(r"(?:^|[=:])onnxruntime(?::|$)", library)]

    require(built["linked_paths"] == [search] and runtime_libraries(built["linked_libs"]) == [static_link],
            "Cargo JSON link attestation differs")
    tag = "[ort-sys 2.0.0-rc.15] cargo:"
    search_prefix = tag + "rustc-link-search="
    link_prefix = tag + "rustc-link-lib="
    searches = []
    libraries = []
    for line in capture:
        directive = line.rstrip("\n")
        if directive.startswith(search_prefix):
            searches.append(directive.removeprefix(search_prefix))
        if directive.startswith(link_prefix):
            libraries.append(directive.removeprefix(link_prefix))
    require(searches == [search] and runtime_libraries(libraries) == [static_link],
            "ORT build script tagged link attestation differs")
    witness = "\n".join((search_prefix + search, link_prefix + static_link))
    return hashlib.sha256(witness.encode()).hexdigest()


def native_build_receipt(binary, built, native_cache, target, capture):
    native = native_cache / "dfbin" / "aarch64-apple-darwin" / ORT_ARCHIVE_SHA
    output_dir = Path(built["out_dir"]).resolve()
    require(output_dir.is_relative_to(target.resolve()), "unexpected ORT build script output directory")
    evidence_hash = cargo_native_attestation(capture, built, native)
    library = native / "libonnxruntime.a"
    require(library.is_file() and not library.is_symlink(), "missing extracted pinned static ONNX Runtime")
    require("onnxruntime" not in subprocess.check_output(["otool", "-L", binary], text=True).lower(),
            "diagnostic unexpectedly links dynamic ONNX Runtime")
    return {"verified_vendor_archive_sha256": ORT_ARCHIVE_SHA, "native_library_sha256": digest(library),
            "build_script_link_directives_sha256": evidence_hash, "static_link": True, "archive_cache_initially_empty": True}


def summarize_arm(status, log, events):
    partitions = [tuple(map(int, match)) for match in PARTITION_LOG.findall(log)]
    nodes = [row for row in events if row.get("cat") == "Node" and row.get("ph") == "X"
             and row.get("name", "").endswith("_kernel_time")]
    coreml = [row for row in nodes if row.get("args", {}).get("provider") == "CoreMLExecutionProvider"]
    target = [row for row in coreml if row["name"] == FAILURE + "_kernel_time"]
    failed = any("probe:typed-encoder-inference " in line and FAILURE in line and "Encoder inference failed" in line
                 and "Unable to compute the prediction using a neural network model" in line
                 and "(error code: -1)" in line for line in log.splitlines())
    cpu = sum(row.get("args", {}).get("provider") == "CPUExecutionProvider" for row in nodes)
    text = re.findall(r"^probe:text (.*)$", log, re.MULTILINE)
    return {
        "exit": status, "partitions": partitions, "target_execution_witness_count": len(target),
        "target_profile_event": {"name": FAILURE + "_kernel_time", "provider": "CoreMLExecutionProvider",
                                 "category": "Node", "phase": "X"} if target else None,
        "other_coreml_node_count": len(coreml) - len(target), "cpu_execution_witness_count": cpu,
        "expected_failure": failed and "probe: initialization or warmup failed" in log,
        "expected_failed_encoder_node": FAILURE if failed else None,
        "provider": re.findall(r"^probe:success (coreml|cpu)$", log, re.MULTILINE),
        "native_ort_pinned": "rel-1.31.0" in log and "402979a" in log,
        "text_sha256": hashlib.sha256(text[0].encode()).hexdigest() if len(text) == 1 else None,
        "model_fallback": "falling back to CPU execution provider" in log,
        "profile_completed": log.count("probe:profile-complete") == 1,
    }


def classify(results):
    a, b, c = (results[key] for key in ARM_NAMES)
    if not all(arm["native_ort_pinned"] and not arm["model_fallback"] and arm["profile_completed"] for arm in (a, b, c)):
        return "INCONCLUSIVE_RUNTIME_OR_PROFILE"
    if (c["exit"] or c["provider"] != ["cpu"] or not c["text_sha256"] or c["partitions"]
            or not c["cpu_execution_witness_count"] or c["target_execution_witness_count"] or c["other_coreml_node_count"]):
        return "INCONCLUSIVE_CPU_CONTROL"
    if a["exit"] != 101 or not a["expected_failure"] or a["provider"]:
        return "INCONCLUSIVE_STOCK_FAILURE_NOT_REPRODUCED"
    if a["partitions"] != [PARTITIONS] or b["partitions"] != a["partitions"]:
        return "INCONCLUSIVE_PARTITION_PARITY"
    if b["exit"] == 101 and b["expected_failure"] and not b["provider"]:
        return "BOTH_COMPUTE_POLICIES_FAIL_SAME_FUSED_NODE"
    if b["exit"] == 0 and b["provider"] == ["coreml"] and b["text_sha256"] == c["text_sha256"] and b["target_execution_witness_count"] > 0:
        return "COMPUTE_UNIT_POLICY_ASSOCIATED_WITH_FAILURE"
    return "INCONCLUSIVE_CPU_ONLY_RESULT_OR_MISSING_OFFLOAD"


PHASES = ("configuration", "engine_load", "engine_warmup", "provider_check",
          "pool_checkout", "transcribe", "transcript_check")
ERROR_CATEGORIES = {
    "model_load_error", "inference_error", "invalid_audio", "io_error", "invalid_input",
    "cancelled", "audio_too_long", "pool_error", "provider_mismatch", "transcript_mismatch",
}
COREML_NODE_ERROR = re.compile(
    r"^(?:probe:ort |probe:typed-encoder-inference inference failed: Encoder inference failed: inference failed: )"
    r"Non-zero status code returned while running (?P<operation>[0-9]{1,20}_CoreML_[0-9]{1,20}_[0-9]{1,10}) node\. "
    r"Name:'(?P<node>CoreMLExecutionProvider_(?P=operation)_[0-9]{1,10})' Status Message: (?P<message>[^\r\n]{1,4096})$"
)
COREML_PREDICTION = re.compile(
    r"Error executing model: Unable to compute the prediction using a neural network model\. "
    r"It can be an invalid input data or broken/unsupported model \(error code: (-?[0-9]{1,3})\)\."
)


def failure_detail(status, log, profile_files, timed_out):
    lines = log.splitlines()

    def marker_values(prefix):
        return [line.removeprefix(prefix) for line in lines if line.startswith(prefix)]

    phases = marker_values("probe:stage ")
    categories = marker_values("probe:category ")
    providers = marker_values("probe:engine-provider ")
    native_errors = {}
    for line in lines:
        if match := COREML_NODE_ERROR.fullmatch(line):
            prediction = COREML_PREDICTION.fullmatch(match["message"])
            key = match["node"], int(prediction[1]) if prediction else None
            source = "ort_logger" if line.startswith("probe:ort ") else "typed_encoder"
            native_errors.setdefault(key, set()).add(source)
    native_failure = None
    if len(native_errors) == 1:
        (node, apple_error_code), sources = next(iter(native_errors.items()))
        native_failure = {
            "provider": "coreml", "node": "historical" if node == FAILURE else "other_coreml",
            "category": "prediction" if apple_error_code is not None else "node_execution",
            "apple_error_code": apple_error_code, "sources": sorted(sources),
        }
    outcome = "timeout" if timed_out else "signal" if status < 0 else "failed" if status else "success"
    if profile_files == 0:
        profile_state = "missing"
    elif profile_files > 1:
        profile_state = "multiple"
    else:
        profile_state = "complete" if lines.count("probe:profile-complete") == 1 else "incomplete"
    return {
        "outcome": outcome,
        "phase": phases[-1] if phases and tuple(phases) == PHASES[:len(phases)] else None,
        "category": categories[0] if len(categories) == 1 and categories[0] in ERROR_CATEGORIES else None,
        "engine_provider": providers[0] if len(providers) == 1 and providers[0] in {"cpu", "coreml"} else None,
        "profile_state": profile_state,
        "native_error_witness": native_failure,
    }


def summarize_profiled_arm(status, log, profiles, diagnostic):
    try:
        events = json.loads(profiles[0].read_text()) if len(profiles) == 1 else []
        require(isinstance(events, list), "unexpected ORT profiling schema")
        return summarize_arm(status, log, events)
    except (OSError, ValueError, TypeError, AttributeError):
        diagnostic["profile_state"] = "invalid"
        raise ValueError("invalid ORT profile") from None


def run_arm(binary, root, models, mode, deadline, arm_diagnostics):
    arm = root / mode
    arm.mkdir()
    cache = models / "coreml_cache"
    require(not cache.exists(), "diagnostic CoreML cache is not cold")
    require(shutil.disk_usage(root).free >= 2 * 1024 ** 3, "insufficient free disk for diagnostic arm")
    env = os.environ | {
        "GIGASTT_COREML_DIAGNOSTIC_MODE": mode, "GIGASTT_COREML_DIAGNOSTIC_MODELS": str(models),
        "GIGASTT_COREML_DIAGNOSTIC_FIXTURE": str(ROOT / FIXTURE), "GIGASTT_COREML_DIAGNOSTIC_OUT": str(arm),
        "GIGASTT_OFFLINE": "1", "RUST_LOG": "info",
    }
    timed_out = False
    try:
        with (arm / "probe.log").open("wb") as log:
            run = subprocess.run([binary, TEST, "--exact", "--ignored", "--nocapture", "--test-threads=1"],
                                 env=env, stdout=log, stderr=subprocess.STDOUT, timeout=min(120, remaining(deadline)))
        status = run.returncode
    except subprocess.TimeoutExpired:
        status = -1
        timed_out = True
    if cache.exists():
        require(cache.is_dir() and not cache.is_symlink(), "invalid CoreML cache path")
        cache.rename(arm / "generated-coreml_cache")
    profiles = list(arm.glob("encoder*.json"))
    raw = arm / "probe.log"
    require(raw.stat().st_size <= 8 * 1024 ** 2, "diagnostic log limit exceeded")
    diagnostics = raw.read_text(errors="replace")
    detail = failure_detail(status, diagnostics, len(profiles), timed_out)
    arm_diagnostics[mode] = detail
    summary = summarize_profiled_arm(status, diagnostics, profiles, detail)
    summary["diagnostic_log_sha256"] = digest(raw)
    summary["profile_sha256"] = digest(profiles[0]) if len(profiles) == 1 else None
    summary["profile_completed"] &= summary["profile_sha256"] is not None
    return summary


def remaining(deadline):
    budget = deadline - time.monotonic()
    require(budget > 0, "diagnostic wall budget exhausted")
    return budget


def build_probe(command, log, env, timeout):
    with log.open("wb") as output, subprocess.Popen(
        command, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT, start_new_session=True,
    ) as compiler:
        try:
            status = compiler.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(compiler.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            compiler.wait()
            raise ValueError("diagnostic build exceeded its time budget") from None
        require(status == 0, "diagnostic build failed")


def compile_probe(root, deadline):
    changed = overlay()
    original = {name: (ROOT / name).read_bytes() if (ROOT / name).exists() else None for name in changed}
    log = root / "build.jsonl"
    target = root / "target"
    native_cache = root / "native-cache"
    native_cache.mkdir()
    env = {name: value for name, value in os.environ.items() if not name.startswith(("ORT_", "PKG_CONFIG"))
           and name not in {"DOCS_RS", "RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CARGO_NET_OFFLINE"}}
    env |= {"CARGO_TARGET_DIR": str(target), "CARGO_BUILD_JOBS": "3", "ORT_CACHE_DIR": str(native_cache),
                        "CARGO_PROFILE_RELEASE_LTO": "false", "CARGO_PROFILE_RELEASE_CODEGEN_UNITS": "8",
                        "CARGO_PROFILE_RELEASE_STRIP": "none", "CARGO_INCREMENTAL": "0"}
    try:
        for name, body in changed.items():
            (ROOT / name).write_text(body)
        command = ["cargo", "test", "--release", "--locked", "-p", "gigastt-core", "--lib", "--features",
                   "coreml", "--no-run", "--message-format=json", "--color", "never", "-vv"]
        build_probe(command, log, env, min(1080, remaining(deadline)))
        with log.open(errors="replace") as capture:
            returned, built = build_outputs(capture)
            require(returned.resolve().is_relative_to(target.resolve()), "unexpected Cargo target directory")
            capture.seek(0)
            return returned, native_build_receipt(returned, built, native_cache, target, capture)
    finally:
        for name, body in original.items():
            if body is None:
                (ROOT / name).unlink(missing_ok=True)
            else:
                (ROOT / name).write_bytes(body)


def fetch_file(path, name, max_bytes, deadline):
    subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location", "--proto", "=https",
                    "--max-time", str(max(1, min(120, int(remaining(deadline))))), "--max-filesize", str(max_bytes), "--output", path, f"{RELEASE}/{name}"],
                   check=True, timeout=min(125, remaining(deadline)))


def fetch_model(directory, name, identity, deadline):
    path = directory / name
    fetch_file(path, name, identity[0], deadline)
    require(path.stat().st_size == identity[0] and digest(path) == identity[1], "exact model identity mismatch")
    signature = directory / (name + ".minisig")
    fetch_file(signature, signature.name, 4096, deadline)
    require(digest(signature) == SIGNATURES[name], "exact model signature identity mismatch")
    subprocess.run(["minisign", "-Vm", path, "-x", signature, "-p", ROOT / PUBLIC_KEY],
                   capture_output=True, check=True, timeout=min(10, remaining(deadline)))


def run(receipt):
    summary = {"status": "INCOMPLETE_DIAGNOSTIC", "base": BASE, "arms": {}, "native_runtime": "ORT 1.31.0 (402979a)"}
    start = time.monotonic()
    deadline = start + 25 * 60
    try:
        require(platform.system() == "Darwin" and platform.machine() == "arm64" and platform.mac_ver()[0].split(".")[0] == "15",
                "the frozen diagnostic requires macOS 15 ARM64")
        require(os.environ.get("GITHUB_REF") == REF and os.environ.get("GITHUB_REPOSITORY") == "ekhodzitsky/gigastt",
                "the diagnostic requires its isolated repository ref")
        require(git("show", "-s", "--format=%P", "HEAD") == BASE and git("rev-parse", "HEAD") == os.environ.get("GITHUB_SHA"),
                "the exact accepted base and dispatched source are required")
        require(set(git("diff", "--name-only", BASE, "HEAD").splitlines()) == set(FILES), "unexpected diagnostic source scope")
        require(not git("status", "--porcelain"), "diagnostic checkout must be clean")
        require(digest(ROOT / FIXTURE) == FIXTURE_SHA, "speech fixture mismatch")
        require(digest(ROOT / PUBLIC_KEY) == PUBLIC_KEY_SHA, "release signature key mismatch")
        rustc = subprocess.check_output(["rustc", "-vV"], text=True).splitlines()
        require(rustc[0] == RUSTC_VERSION and f"commit-hash: {RUSTC_COMMIT}" in rustc
                and "host: aarch64-apple-darwin" in rustc, "pinned macOS Rust compiler required")
        summary["rustc_commit"] = RUSTC_COMMIT
        summary["ort_native_archive_expected_sha256"] = ORT_ARCHIVE_SHA
        summary["cargo_lock_sha256"] = digest(ROOT / "Cargo.lock")
        summary["macos_version"] = platform.mac_ver()[0]
        summary["head"] = git("rev-parse", "HEAD")
        summary["fixture_sha256"] = FIXTURE_SHA
        summary["models_sha256"] = {name: sha for name, (_, sha) in MODELS.items()}
        summary["model_signatures_sha256"] = SIGNATURES
        summary["release_public_key_sha256"] = PUBLIC_KEY_SHA
        with tempfile.TemporaryDirectory(prefix="gigastt-coreml-diagnostic-") as temporary:
            root = Path(temporary)
            require(shutil.disk_usage(root).free >= 8 * 1024 ** 3, "insufficient free diagnostic build disk")
            models = root / "models"
            models.mkdir()
            with ThreadPoolExecutor(max_workers=2) as pool:
                results = [pool.submit(fetch_model, models, name, identity, min(deadline, start + 155)) for name, identity in MODELS.items()]
                for result in results:
                    result.result()
            binary, summary["native_build"] = compile_probe(root, deadline)
            require(not git("status", "--porcelain"), "checkout was not restored")
            summary["binary_sha256"] = digest(binary)
            require(shutil.disk_usage(root).free >= 4 * 1024 ** 3, "insufficient free disk after diagnostic build")
            arm_diagnostics = summary["arm_diagnostics"] = {}
            for mode in ARM_NAMES:
                summary["arms"][mode] = run_arm(binary, root, models, mode, deadline, arm_diagnostics)
            require(all(digest(models / name) == sha for name, (_, sha) in MODELS.items()), "models changed during diagnostic")
            summary["status"] = classify(summary["arms"])
            print(summary["status"], flush=True)
    finally:
        summary["elapsed_seconds"] = round(time.monotonic() - start, 3)
        receipt.write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")


class DiagnosticTests(unittest.TestCase):
    def sample(self):
        p = {"native_ort_pinned": True, "model_fallback": False, "profile_completed": True,
             "partitions": [PARTITIONS], "expected_failure": False, "exit": 0, "provider": ["coreml"],
             "text_sha256": "text", "target_execution_witness_count": 1, "cpu_execution_witness_count": 1, "other_coreml_node_count": 0}
        return {"cpu-and-ne": p | {"exit": 101, "provider": [], "expected_failure": True},
                "cpu-only": p, "ort-cpu": p | {"provider": ["cpu"], "partitions": [], "target_execution_witness_count": 0}}

    def test_accepts_only_same_target_coreml_execution(self):
        data = self.sample()
        self.assertEqual(classify(data), "COMPUTE_UNIT_POLICY_ASSOCIATED_WITH_FAILURE")
        data["cpu-only"]["target_execution_witness_count"] = 0
        self.assertEqual(classify(data), "INCONCLUSIVE_CPU_ONLY_RESULT_OR_MISSING_OFFLOAD")

    def test_discriminates_failure_of_both_policies(self):
        data = self.sample()
        data["cpu-only"] = data["cpu-and-ne"].copy()
        self.assertEqual(classify(data), "BOTH_COMPUTE_POLICIES_FAIL_SAME_FUSED_NODE")

    def test_rejects_partition_changes_and_missing_cpu_control(self):
        data = self.sample()
        data["cpu-only"]["partitions"] = [(1, 2101, 1657)]
        self.assertEqual(classify(data), "INCONCLUSIVE_PARTITION_PARITY")
        data["ort-cpu"]["exit"] = 1
        self.assertEqual(classify(data), "INCONCLUSIVE_CPU_CONTROL")

    def test_rejects_missing_original_failure_and_fallback(self):
        data = self.sample()
        data["cpu-and-ne"]["expected_failure"] = False
        self.assertEqual(classify(data), "INCONCLUSIVE_STOCK_FAILURE_NOT_REPRODUCED")
        data["cpu-only"]["model_fallback"] = True
        self.assertEqual(classify(data), "INCONCLUSIVE_RUNTIME_OR_PROFILE")

    def test_coreml_provider_event_must_identify_exact_target(self):
        log = "probe:native rel-1.31.0 402979a\nprobe:profile-complete\nprobe:success coreml\nprobe:text тенге"
        node = {"cat": "Node", "ph": "X", "name": FAILURE + "_kernel_time", "args": {"provider": "CoreMLExecutionProvider"}}
        self.assertEqual(summarize_arm(0, log, [node])["target_execution_witness_count"], 1)
        node["args"]["provider"] = "CPUExecutionProvider"
        self.assertEqual(summarize_arm(0, log, [node])["target_execution_witness_count"], 0)

    def test_requires_same_line_encoder_failure(self):
        log = ("probe: initialization or warmup failed\nprobe:typed-encoder-inference Encoder inference failed: " + FAILURE
               + " Unable to compute the prediction using a neural network model (error code: -1)")
        self.assertTrue(summarize_arm(101, log, [])["expected_failure"])
        self.assertFalse(summarize_arm(101, log.replace(FAILURE, FAILURE + "\n"), [])["expected_failure"])

    def test_cpu_control_requires_cpu_profile_event(self):
        data = self.sample()
        data["ort-cpu"]["cpu_execution_witness_count"] = 0
        self.assertEqual(classify(data), "INCONCLUSIVE_CPU_CONTROL")

    def test_cargo_evidence_requires_benchmark_test_binary_and_native_script(self):
        artifact = {"reason": "compiler-artifact", "profile": {"test": True},
                    "target": {"name": "gigastt_core"}, "executable": "/tmp/test-binary"}
        script = {"reason": "build-script-executed", "package_id": ORT_PACKAGE_ID}
        with self.assertRaisesRegex(ValueError, "ORT build script"):
            build_outputs([json.dumps(artifact)])
        self.assertEqual(build_outputs(map(json.dumps, (artifact, script))),
                         (Path("/tmp/test-binary"), script))
        with self.assertRaisesRegex(ValueError, "one exact ORT build script"):
            build_outputs(map(json.dumps, (artifact, script, script)))
        with self.assertRaisesRegex(ValueError, "one exact ORT build script"):
            alternate = script | {"package_id": "path+file:///tmp/ort-sys#ort-sys@2.0.0-rc.15"}
            build_outputs(map(json.dumps, (artifact, alternate)))

    def test_cargo_attestation_cross_checks_json_and_unique_tagged_directives(self):
        native = Path("/tmp/pinned native")
        search = f"native={native}"
        tag = "[ort-sys 2.0.0-rc.15] cargo:"
        tagged_search = f"{tag}rustc-link-search={search}"
        tagged_static = f"{tag}rustc-link-lib=static=onnxruntime"
        tagged_framework = f"{tag}rustc-link-lib=framework=CoreML"
        captured = "\n".join((tagged_search, tagged_static, tagged_framework))
        built = {"linked_paths": [search], "linked_libs": ["framework=CoreML", "static=onnxruntime"]}
        self.assertEqual(cargo_native_attestation(captured.splitlines(), built, native),
                         hashlib.sha256("\n".join((tagged_search, tagged_static)).encode()).hexdigest())
        bad_captures = {
            "missing tagged evidence": tagged_framework,
            "wrong package": captured.replace("[ort-sys ", "[other-sys "),
            "wrong native path": captured.replace(search, "native=/tmp/unpinned"),
            "duplicate tagged directive": captured + "\n" + tagged_static,
            "ambiguous tagged native path": captured + f"\n{tag}rustc-link-search=native=/tmp/unpinned",
            "contradictory tagged library": captured + f"\n{tag}rustc-link-lib=dylib=onnxruntime",
        }
        for label, bad_capture in bad_captures.items():
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, "tagged link attestation"):
                cargo_native_attestation(bad_capture.splitlines(), built, native)
        bad_messages = {
            "missing JSON search": built | {"linked_paths": []},
            "ambiguous JSON native path": built | {"linked_paths": [search, "native=/tmp/unpinned"]},
            "contradictory JSON library": built | {"linked_libs": ["static=onnxruntime", "dylib=onnxruntime"]},
        }
        for label, bad_message in bad_messages.items():
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, "Cargo JSON link attestation"):
                cargo_native_attestation(captured.splitlines(), bad_message, native)

    def test_failure_detail_recognizes_archived_native_shape_without_affecting_original_predicate(self):
        native = (
            "Non-zero status code returned while running 4690602444414826299_CoreML_4690602444414826299_4 node. "
            f"Name:'{FAILURE}' Status Message: Error executing model: Unable to compute the prediction using "
            "a neural network model. It can be an invalid input data or broken/unsupported model (error code: -1)."
        )
        stages = "probe:stage configuration\nprobe:stage engine_load\nprobe:stage engine_warmup\n"
        log = stages + "probe:category inference_error\nprobe:ort " + native
        detail = failure_detail(101, log, 0, False)
        self.assertEqual(detail, {
            "outcome": "failed", "phase": "engine_warmup", "category": "inference_error",
            "engine_provider": None, "profile_state": "missing",
            "native_error_witness": {"provider": "coreml", "node": "historical", "category": "prediction", "apple_error_code": -1,
                                     "sources": ["ort_logger"]},
        })
        self.assertFalse(summarize_arm(101, log, [])["expected_failure"])
        typed = "probe:typed-encoder-inference inference failed: Encoder inference failed: inference failed: " + native
        both = failure_detail(101, log + "\n" + typed, 1, False)
        self.assertEqual(both["native_error_witness"]["sources"], ["ort_logger", "typed_encoder"])
        other_log = log.replace("4690602444414826299", "824451").replace("error code: -1", "error code: -23")
        other = failure_detail(101, other_log, 1, False)
        self.assertEqual(other["native_error_witness"], {
            "provider": "coreml", "node": "other_coreml", "category": "prediction", "apple_error_code": -23,
            "sources": ["ort_logger"],
        })
        self.assertEqual(other["profile_state"], "incomplete")
        self.assertNotIn("824451", json.dumps(other))
        conflict = failure_detail(101, log + "\n" + other_log.splitlines()[-1], 2, False)
        self.assertIsNone(conflict["native_error_witness"])
        self.assertEqual(conflict["profile_state"], "multiple")

    def test_failure_detail_redacts_unknown_and_conflicting_markers(self):
        log = ("prefix probe:stage engine_load\nprobe:stage configuration\nprobe:stage engine_load\n"
               "probe:category /private/case.wav\nprobe:category inference_error\n"
               "probe:category model_load_error\nprobe:engine-provider key=private\n"
               "probe:ort user supplied (error code: -42).\nprobe:profile-complete\n"
               "probe:profile-complete\nprobe:text never-publish-this\n")
        detail = failure_detail(101, log, 1, False)
        self.assertEqual(detail, {
            "outcome": "failed", "phase": "engine_load", "category": None,
            "engine_provider": None, "profile_state": "incomplete", "native_error_witness": None,
        })
        self.assertNotIn("private", json.dumps(detail))
        log += "probe:stage engine_load\n"
        self.assertIsNone(failure_detail(101, log, 1, False)["phase"])

    def test_failure_detail_separates_timeout_signal_and_profile_success(self):
        ended = ("running 1 test\ntest coreml_compute_probe::test_explicit_coreml_compute_unit_probe ... "
                 "\nprobe:stage configuration\nprobe:stage engine_load\nprobe:stage engine_warmup\n"
                 "probe:stage provider_check\nprobe:engine-provider cpu\nprobe:stage pool_checkout\n"
                 "probe:stage transcribe\nprobe:stage transcript_check\nprobe:profile-complete\n")
        complete = failure_detail(0, ended, 1, False)
        self.assertEqual(complete, {
            "outcome": "success", "phase": "transcript_check", "category": None, "engine_provider": "cpu",
            "profile_state": "complete", "native_error_witness": None,
        })
        self.assertEqual(failure_detail(-1, "probe:stage configuration\n", 0, True)["outcome"], "timeout")
        self.assertEqual(failure_detail(-1, "probe:stage configuration\n", 0, False)["outcome"], "signal")
        self.assertIsNone(failure_detail(101, "", 0, False)["phase"])

    def test_invalid_profile_still_retains_failure_stage_but_cannot_pass_gate(self):
        with tempfile.TemporaryDirectory() as temporary:
            profile = Path(temporary) / "encoder.json"
            for payload in ("[{", '{"private_file":"/tmp/private"}', "[42]",
                            '[{"cat":"Node","ph":"X","name":"x_kernel_time","args":null}]'):
                with self.subTest(payload_type=payload[0]):
                    profile.write_text(payload)
                    log = "probe:stage configuration\nprobe:stage engine_load\nprobe:category model_load_error\n"
                    diagnostic = failure_detail(101, log, 1, False)
                    with self.assertRaisesRegex(ValueError, "^invalid ORT profile$"):
                        summarize_profiled_arm(101, log, [profile], diagnostic)
                    self.assertEqual(diagnostic["profile_state"], "invalid")
                    self.assertEqual(diagnostic["phase"], "engine_load")
                    self.assertEqual(diagnostic["category"], "model_load_error")

    def test_overlay_applies_to_exact_workflow_base(self):
        output = overlay()
        self.assertEqual(set(output), {FACTORY, SESSION, LOAD, LIB, CORE + "coreml_compute_probe.rs"})
        self.assertIn('eprintln!("probe:stage engine_warmup");', output[LOAD])
        self.assertIn("#[cfg(test)]\n                let units", output[FACTORY])
        self.assertIn("crate::model::coreml_cache_dir(p)", output[FACTORY])
        self.assertIn("#[cfg(all(test, feature = \"coreml\"))]\nimpl Drop", output[SESSION])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    if args.self_test:
        unittest.main(argv=["coreml-compute-probe.py"], exit=True)
    else:
        run(args.receipt)


if __name__ == "__main__":
    main()
