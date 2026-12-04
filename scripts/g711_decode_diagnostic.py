#!/usr/bin/env python3
"""Run one fixed, separate G.711 release comparison on a hosted Linux runner."""

import argparse
import json
import os
import re
from pathlib import Path
import platform
import shutil
import statistics
import struct
import subprocess
import tempfile
import time

from criterion_pilot import binary_hash, measure, positive
from revision_build import build, digest, executable_record, target_directory

ROOT = Path(__file__).resolve().parent.parent
ROLES = {
    "base": (
        "827e8a8cf8f0ca884ac902f3d9d13c91488d299a",
        "a1b56aaead584a2b10f6d95168557594cc6984da",
        "825a23e86ca54f733ba29be6c757010c837a1c9d810d6d786552e9f42a9d9ad9",
        "25ea9cd32b7dcbd262acdb15206d350c476fdd359781faa917d8a0b56eec0ae8",
    ),
    "candidate": (
        "978256762fb043c933ed63f14ea3be9c22d1de57",
        "10b2a104ee5eb449cda6758bed2adf84fbfbc61b",
        "082686628545335df42d8d6d3c2fb689ca4026a5915b6db75bf7058d7bafd61b",
        "dc5c53177ec63bbef3df19414c2e0237635bbba631ec3241773821258b3619de",
    ),
}
INPUTS = {
    "benches/decode.rs": "f7d02fe82e1a1d890f49425ea950fe2988c628426cd79b2fb219ba4c4cec7137",
    "tests/fixtures/telephony/g711_alaw_benchmark.alaw": "7d763fbc12a50dc20682c9de917487de50f53c26a8fa2236fdd0cdfb407ac211",
    "tests/fixtures/telephony/g711_mulaw_benchmark.ulaw": "68fadc2b4b48b500b5b24f1125b1d0e0b0e4ba9efb8e0ccd2163bdd066b5404f",
    "tests/fixtures/telephony/tone_src.wav": "01bdcf408b68cc34bb540599fc9c43b73cfc3322018e3bb815c7449de7aabcb1",
    "tests/fixtures/telephony/g722_tone.wav": "697a97050f5d2b2969d4714be98401f5ea96507844d244b8fef49bde9cbc0ee5",
}
CASES = (
    "decode_audio/pcm16_wav_3s",
    "decode_audio/g711_alaw_wav_8k",
    "decode_audio/g711_mulaw_wav_8k",
    "decode_telephony_raw/raw_pcmu_8k",
)
PHASES = ("decode_only", "fresh_resampler", "cached_resampler")
# Each role runs first four times in every comparison and null series.
MODES = {
    "aa": ("base", "base"),
    "ab": ("base", "candidate"),
    "bb": ("candidate", "candidate"),
}
PAIRS = 8
LIMIT = 0.05
GIB = 1024**3


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def git(source, *args):
    return subprocess.check_output(["git", *args], cwd=source, text=True).strip()


def record_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def validate_source(source, role):
    revision, tree, lock, _ = ROLES[role]
    require(git(source, "rev-parse", "HEAD") == revision, f"{role} commit mismatch")
    require(git(source, "rev-parse", "HEAD^{tree}") == tree, f"{role} tree mismatch")
    require(not git(source, "status", "--porcelain"), f"{role} checkout not clean")
    for relative, expected in {**INPUTS, "Cargo.lock": lock}.items():
        path = Path(relative) if relative == "Cargo.lock" else Path("crates/gigastt-core") / relative
        require(binary_hash(source / path) == expected, f"{role} pin mismatch for {relative}")


def select_binary(record, name, kind):
    artifacts = [a for a in record["executables"] if a["target"] == name and a["kind"] == [kind]]
    require(len(artifacts) == 1, f"expected one {name} {kind} executable")
    artifact = artifacts[0]
    require(executable_record(artifact["path"], record["target_dir"])["sha256"] == artifact["sha256"],
            f"{name} executable differs from its build record")
    return artifact


def native_closure(binary):
    segments = subprocess.check_output(["readelf", "-lW", binary["path"]], text=True)
    interpreters = re.findall(r"Requesting program interpreter: ([^\]]+)\]", segments)
    require(len(interpreters) == 1, "expected exactly one ELF program interpreter")
    interpreter = Path(interpreters[0]).resolve(strict=True)
    lines = subprocess.check_output(["ldd", binary["path"]], text=True).splitlines()
    dependencies = {}
    interpreter_loaded = False
    for line in lines:
        entry = line.split()
        require(entry, "empty native dependency entry")
        if entry[0] == "linux-vdso.so.1":
            continue
        if len(entry) == 2 and entry[0].startswith("/"):
            interpreter_loaded = Path(entry[0]).resolve(strict=True) == interpreter
            continue
        require(len(entry) == 4 and entry[1] == "=>" and entry[2].startswith("/"),
                "unresolved native dependency")
        require(entry[0] not in dependencies, "duplicate loaded native dependency")
        dependencies[entry[0]] = binary_hash(entry[2])
    require(interpreter_loaded and dependencies, "incomplete dynamic closure")
    return {"interpreter_sha256": binary_hash(interpreter), "libraries": dependencies}


def validate_binaries(binaries, *, historical):
    closures = {}
    for role, binary in binaries.items():
        expected = ROLES[role][3] if historical else binary["sha256"]
        require(binary_hash(binary["path"]) == expected, "measurement ELF changed")
        closures[role] = native_closure(binary)
    require(closures["base"] == closures["candidate"], "native loaders or dependencies differ across arms")
    return closures


def host_sample(cpu):
    fields = Path("/proc/stat").read_text().splitlines()
    counts = next(line for line in fields if line.startswith(f"cpu{cpu} ")).split()[1:9]
    return {"epoch": time.time(), "cpu": cpu,
            "cpu_ticks": dict(zip(("user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal"),
                                  map(int, counts), strict=True)),
            "load_average": os.getloadavg()}



def fixtures(source, destination):
    payload_root = source / "crates/gigastt-core/tests/fixtures/telephony"
    for law, tag, suffix in (("alaw", 6, "alaw"), ("mulaw", 7, "ulaw")):
        data = (payload_root / f"g711_{law}_benchmark.{suffix}").read_bytes()
        require(len(data) == 24_000, f"unexpected {law} fixture length")
        (destination / f"{law}.{suffix}").write_bytes(data)
        header = struct.pack("<4sI4s4sIHHIIHHH4sI", b"RIFF", 38 + len(data), b"WAVE",
                             b"fmt ", 18, tag, 1, 8000, 8000, 1, 8, 0, b"data", len(data))
        (destination / f"{law}.wav").write_bytes(header + data)


def bounds(pairs):
    require(len(pairs) == PAIRS, "incomplete run series")
    ratios = [positive(b) / positive(a) for a, b in pairs]
    return {"ratios": ratios, "median": statistics.median(ratios),
            "interval": [min(ratios), max(ratios)]}


def classify(series):
    estimates = {mode: bounds(series[mode]) for mode in MODES}
    for mode in ("aa", "bb"):
        lower, upper = estimates[mode]["interval"]
        if lower < 1 - LIMIT or upper > 1 + LIMIT:
            return {"outcome": "UNSTABLE_CONTROL", "estimates": estimates}
    lower, upper = estimates["ab"]["interval"]
    if lower > 1 + LIMIT:
        outcome = "REPRODUCED_ABOVE_5_PERCENT"
    elif upper <= 1 + LIMIT:
        outcome = "NARROW_RUN_WITHIN_LIMIT"
    else:
        outcome = "INCONCLUSIVE"
    return {"outcome": outcome, "estimates": estimates}


def schedule(index):
    modes = tuple(MODES)
    order = (0, 1) if index % 2 == 0 else (1, 0)
    rotated = modes[index % len(modes):] + modes[:index % len(modes)]
    return tuple(reversed(rotated)) if index % 2 else rotated, order


def retained_criterion_measurement(binary, case, directory, source):
    result = measure(binary, case, directory, source)
    sample = json.loads((directory / case / "main/sample.json").read_text())
    result["samples"] = {field: [positive(value) for value in sample[field]]
                         for field in ("iters", "times")}
    require(all(len(series) == 10 for series in result["samples"].values()), "invalid sample count")
    return result


def phase_measure(binary, phase, directory):
    argv = [binary["path"], phase, str(directory)]
    start = time.time()
    completed = subprocess.run(argv, text=True, capture_output=True, timeout=15)
    completed.check_returncode()
    return {"mean_ns": positive(float(completed.stdout.strip())), "argv": argv,
            "started_epoch": start, "finished_epoch": time.time(), "binary_sha256": binary["sha256"]}


def compare_eight(measure_arm, save):
    pairs = {mode: [] for mode in MODES}
    for index in range(PAIRS):
        modes, order = schedule(index)
        for mode in modes:
            arms = [None, None]
            for arm in order:
                role = MODES[mode][arm]
                arms[arm] = measure_arm(role, index, mode, arm)
                save({"pair": index, "mode": mode, "execution_order": order,
                      "arm": arm, **arms[arm]})
            pairs[mode].append(tuple(result["mean_ns"] for result in arms))
    return classify(pairs)


def run(output, temporary_root):
    require(platform.system() == "Linux" and platform.machine() == "x86_64",
            "expected hosted Linux x86-64")
    require(os.environ.get("GITHUB_ACTIONS") == "true" and
            os.environ.get("RUNNER_ENVIRONMENT") == "github-hosted",
            "timing must run on hosted Actions")
    os_release = platform.freedesktop_os_release()
    require(os_release.get("ID") == "ubuntu" and os_release.get("VERSION_ID") == "26.04",
            "expected hosted Ubuntu 26.04")
    require(os.environ.get("ImageOS") and os.environ.get("ImageVersion"), "missing hosted image identity")
    require(not os.environ.get("LD_PRELOAD") and not os.environ.get("LD_LIBRARY_PATH"),
            "unexpected loader override")
    compiler = subprocess.check_output(["rustc", "-Vv"], text=True)
    require(compiler.startswith("rustc 1.100.1 ") and "20ddd0171" in compiler,
            "mismatched Rust 1.100.1 compiler")
    protoc = subprocess.check_output(["protoc", "--version"], text=True).strip()
    require(protoc == "libprotoc 3.21.12", "mismatched protoc")
    require(shutil.disk_usage(output.parent).free >= 20 * GIB, "insufficient build disk")
    output.mkdir(exist_ok=False)
    metadata = {"rustc": compiler, "protoc": protoc, "system": platform.platform(),
                "host_image": [os.environ.get("ImageOS"), os.environ.get("ImageVersion")],
                "roles": {}, "cases": {}, "phases": {}, "complete": False,
                "historical_native_closure_verified": False}
    record_json(output / "report.json", metadata)
    with tempfile.TemporaryDirectory(prefix="gigastt-benchmark-revisions-", dir=temporary_root) as temp:
        sources = {}
        binaries = {}
        probes = {}
        try:
            for role, (revision, _, _, pinned_binary) in ROLES.items():
                source = Path(temp) / role
                subprocess.run(["git", "worktree", "add", "--detach", str(source), revision],
                               cwd=ROOT, check=True)
                sources[role] = source
                validate_source(source, role)
                target = target_directory(ROOT / "target/benchmark-builds", role, revision)
                args = ["bench", "-p", "gigastt-core", "--locked", "--features", "__internals", "--no-run"]
                provenance = build(source, target, args, output / f"{role}-build.jsonl")
                artifact = select_binary(provenance, "decode", "bench")
                require(artifact["sha256"] == pinned_binary, f"historical {role} decode ELF not reproduced")
                binaries[role] = artifact
                metadata["roles"][role] = {"decode": artifact, "source": revision,
                                           "tree": provenance["source_tree"], "lock_sha256": ROLES[role][2]}
                record_json(output / "report.json", metadata)

            # The PCM/phase probe is compiled only after both historical ELFs are sealed.
            for role, source in sources.items():
                example = source / "crates/gigastt-core/examples/g711_diagnostic_probe.rs"
                require(not example.exists(), "unexpected existing probe target")
                shutil.copyfile(ROOT / "scripts/g711-diagnostic-probe.rs", example)
                try:
                    target = target_directory(ROOT / "target/benchmark-builds", role, ROLES[role][0])
                    args = ["build", "--release", "--locked", "-p", "gigastt-core",
                            "--features", "__internals", "--example", "g711_diagnostic_probe"]
                    result = build(source, target, args, output / f"{role}-probe-build.jsonl")
                    probes[role] = select_binary(result, "g711_diagnostic_probe", "example")
                finally:
                    example.unlink()
                validate_source(source, role)
                directory = output / f"{role}-pcm"
                directory.mkdir()
                fixtures(source, directory)
                subprocess.run([probes[role]["path"], "pcm", str(directory)], check=True, timeout=15)
                pcm = {f.name: binary_hash(f) for f in directory.glob("*.f32le")}
                require(len(pcm) == 3, "expected three completed PCM outputs")
                metadata["roles"][role]["pcm"] = pcm
                metadata["roles"][role]["phase_probe"] = probes[role]
            require(metadata["roles"]["base"]["pcm"] == metadata["roles"]["candidate"]["pcm"],
                    "exact public decode PCM differs")
            require(shutil.disk_usage(output).free >= 8 * GIB, "insufficient measurement disk")
            affinity = os.sched_getaffinity(0)
            require(affinity, "no available CPU")
            cpu = min(affinity)
            metadata["timed_cpu"] = cpu
            metadata["native_closure"] = validate_binaries(binaries, historical=True)
            metadata["phase_native_closure"] = validate_binaries(probes, historical=False)
            metadata["host_before"] = host_sample(cpu)
            record_json(output / "report.json", metadata)
            os.sched_setaffinity(0, {cpu})
            with (output / "measurements.jsonl").open("x", buffering=1) as raw:
                def recorder(case):
                    return lambda observation: raw.write(json.dumps({"case": case, **observation}) + "\n")

                for case in CASES:
                    def arm(role, index, mode, arm_number):
                        directory = output / case / f"{index}-{mode}" / str(arm_number)
                        return retained_criterion_measurement(binaries[role], case, directory, sources[role])

                    metadata["cases"][case] = compare_eight(arm, recorder(case))
                    record_json(output / "report.json", metadata)
                    result = metadata["cases"][case]
                    require(result["outcome"] != "UNSTABLE_CONTROL", f"unstable A/A or B/B for {case}")
                    if case == CASES[0]:
                        lower, upper = result["estimates"]["ab"]["interval"]
                        require(lower >= 1 - LIMIT and upper <= 1 + LIMIT, "PCM16 negative control failed")

                reproduce = any(case["outcome"] == "REPRODUCED_ABOVE_5_PERCENT"
                                for case in metadata["cases"].values())
                for phase in PHASES if reproduce else ():
                    def arm(role, _index, _mode, _arm_number):
                        return phase_measure(probes[role], phase, output / f"{role}-pcm")

                    phase_result = compare_eight(arm, recorder(phase))
                    metadata["phases"][phase] = phase_result
                    record_json(output / "report.json", metadata)
                    require(phase_result["outcome"] != "UNSTABLE_CONTROL", f"unstable phase controls for {phase}")
            require(validate_binaries(binaries, historical=True) == metadata["native_closure"],
                    "timed decode native closure changed")
            require(validate_binaries(probes, historical=False) == metadata["phase_native_closure"],
                    "timed phase probe native closure changed")
            metadata["host_after"] = host_sample(cpu)
            metadata["complete"] = True
            record_json(output / "report.json", metadata)
        finally:
            for source in reversed(sources.values()):
                subprocess.run(["git", "worktree", "remove", str(source)], cwd=ROOT, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--temporary-root", type=Path)
    options = parser.parse_args()
    run(options.output.resolve(), options.temporary_root)
