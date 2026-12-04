"""Pinned build, signed artifact and phase parsing helpers from the existing CoreML diagnostic.

This module cannot launch a compute-unit investigation. The staged specialization
overlay is compiled without writing source files.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
ROOT = Path(__file__).resolve().parents[1]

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

PARTITION_LOG = re.compile(r"partitions supported by CoreML: (\d+) number of nodes in the graph: (\d+) number of nodes supported by CoreML: (\d+)")

def require(condition, message):
    if not condition:
        raise ValueError(message)

def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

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

def remaining(deadline):
    budget = deadline - time.monotonic()
    require(budget > 0, "diagnostic wall budget exhausted")
    return budget

class CompileFailure(ValueError):
    def __init__(self, code):
        super().__init__(code)
        self.code = code

def build_failure_code(log):
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - 256 * 1024))
        tail = stream.read(256 * 1024).lower()
    if b"could not find `protoc`" in tail or b"failed to find protoc" in tail:
        return "cargo_protoc_missing"
    if b"failed to parse manifest" in tail or b"could not find `cargo.toml`" in tail:
        return "cargo_manifest_rejected"
    if (re.search(rb"linking with [^\r\n]+ failed", tail)
            or b"linker command failed" in tail or b"undefined symbols for architecture" in tail):
        return "cargo_link_failed"
    return "cargo_build_failed"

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
            raise CompileFailure("cargo_build_timeout") from None
        if status != 0:
            raise CompileFailure(build_failure_code(log))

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

def compile_probe(root, deadline, protoc):
    log = root / "build.jsonl"
    target = root / "target"
    native_cache = root / "native-cache"
    native_cache.mkdir()
    env = {name: value for name, value in os.environ.items() if not name.startswith(("ORT_", "PKG_CONFIG"))
           and name not in {"DOCS_RS", "RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CARGO_NET_OFFLINE"}}
    env |= {"CARGO_TARGET_DIR": str(target), "CARGO_BUILD_JOBS": "3", "ORT_CACHE_DIR": str(native_cache),
            "CARGO_PROFILE_RELEASE_LTO": "false", "CARGO_PROFILE_RELEASE_CODEGEN_UNITS": "8",
            "CARGO_PROFILE_RELEASE_STRIP": "none", "CARGO_INCREMENTAL": "0", "PROTOC": str(protoc)}
    command = ["cargo", "test", "--release", "--locked", "-p", "gigastt-core", "--lib", "--features",
               "coreml", "--no-run", "--message-format=json", "--color", "never", "-vv"]
    try:
        build_probe(command, log, env, min(1080, remaining(deadline)))
    except OSError:
        raise CompileFailure("cargo_process_unavailable") from None
    with log.open(errors="replace") as capture:
        try:
            returned, built = build_outputs(capture)
            require(returned.resolve().is_relative_to(target.resolve()), "unexpected Cargo target directory")
        except (AttributeError, TypeError, ValueError):
            raise CompileFailure("cargo_artifact_manifest_invalid") from None
        capture.seek(0)
        try:
            return returned, native_build_receipt(returned, built, native_cache, target, capture)
        except (KeyError, OSError, TypeError, ValueError, subprocess.SubprocessError):
            raise CompileFailure("ort_link_attestation_failed") from None
