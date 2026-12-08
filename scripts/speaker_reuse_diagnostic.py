"""Prospective same-run qualification for reusing the existing candidate libtest.

No production workflow calls this module. The caller must preserve the three
existing build roles and original speaker gate, and supply the ordinary
Cargo-test runtime environment witness before invoking the diagnostic.
"""
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import time


from speaker_reuse_provenance import (
    ORACLE, RESOURCE, GROUP, MODEL_SHA, file_digest, test_artifact, parse_linkage,
    verify_roles, verify_witness,
)


class Budget:
    """One fixed cumulative deadline, never renewed between child processes."""
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.end = clock() + 480.0

    def timeout(self):
        remaining = self.end - self.clock()
        if remaining <= 0:
            raise TimeoutError("speaker reuse diagnostic deadline exhausted")
        return min(180.0, remaining)


def schedule():
    for round_index in range(3):
        order = ("ordinary", "injected") if round_index != 1 else ("injected", "ordinary")
        for side in order:
            for label, test in GROUP:
                yield round_index, side, label, test


def positive(value):
    if (isinstance(value, bool) or not isinstance(value, (float, int))
            or not math.isfinite(value) or value <= 0):
        raise ValueError("expected finite positive measurement")
    return value


def exact_int(value, expected=None):
    if type(value) is not int or value < 1 or (expected is not None and value != expected):
        raise ValueError("unexpected integer protocol field")
    return value


def one_record(log, marker):
    def invalid_constant(value):
        raise ValueError(f"invalid JSON constant: {value}")

    def unique_fields(pairs):
        if len({k for k, _ in pairs}) != len(pairs):
            raise ValueError("duplicate JSON fields")
        return dict(pairs)

    records = [json.loads(line.partition(marker)[2], parse_constant=invalid_constant,
                          object_pairs_hook=unique_fields)
               for line in log.splitlines() if marker in line]
    if len(records) != 1 or not isinstance(records[0], dict):
        raise ValueError(f"missing/duplicate/invalid {marker} record")
    return records[0]


def rounds(record, measured, reference):
    a = record[measured + "_round_seconds"]
    b = record[reference + "_round_seconds"]
    if not isinstance(a, list) or not isinstance(b, list) or len(a) != 7 or len(b) != 7:
        raise ValueError("expected seven complete original test rounds")
    a, b = [positive(x) for x in a], [positive(x) for x in b]
    for field, expected in ((measured + "_seconds", statistics.median(a)),
                            (reference + "_seconds", statistics.median(b)),
                            ("ratio", statistics.median(x / y for x, y in zip(a, b)))):
        if not math.isclose(positive(record[field]), expected, rel_tol=1e-10):
            raise ValueError(f"inconsistent {field} summary")


def verify_listing(log, test):
    lines = [line.strip() for line in log.splitlines() if line.strip()]
    if lines != [test + ": test", "1 test, 0 benchmarks"]:
        raise ValueError("missing or additional ignored test in exact listing")


def parse_log(log, label):
    expected_test = ORACLE if label == "oracle" else RESOURCE
    if len(re.findall(r"(?m)^test " + re.escape(expected_test) + r" \.\.\.", log)) != 1:
        raise ValueError("unexpected named test result")
    if (len(re.findall(r"(?m)^running 1 test\s*$", log)) != 1
            or len(re.findall(r"(?m)^test result: ok\. 1 passed; 0 failed; 0 ignored; 0 measured;",
                              log)) != 1):
        raise ValueError("exact ignored test did not complete successfully")
    try:
        if label == "oracle":
            record = one_record(log, "speaker performance ")
            exact_int(record["clips"], 9)
            exact_int(record["rounds"], 7)
            exact_int(record["intra_threads"])
            if not isinstance(record["onnx_runtime"], str) or not record["onnx_runtime"]:
                raise ValueError("missing ORT identity")
            positive(record["load_seconds"])
            rounds(record, "candidate", "oracle")
            if record["ratio"] > 1.20:
                raise ValueError("original CPU oracle ratio gate failed")
            legacy = one_record(log, "legacy tract control ")
            rounds(legacy, "legacy", "oracle")
            threaded = one_record(log, "single-thread CPU control ")
            exact_int(threaded["intra_threads"], 1)
            positive(threaded["seconds"])
            return {**record, "legacy_control": legacy, "threaded_control": threaded}
        if label not in ("production", "legacy-tract"):
            raise ValueError("unexpected resource backend")
        record = one_record(log, "speaker resources ")
        if record["backend"] != label:
            raise ValueError("wrong backend in resource test")
        exact_int(record["pool_size"], 4)
        exact_int(record["rss_kib"])
        exact_int(record["peak_rss_kib"])
        if record["peak_rss_kib"] < record["rss_kib"]:
            raise ValueError("peak RSS below current RSS")
        positive(record["load_seconds"])
        return record
    except (KeyError, TypeError) as error:
        raise ValueError(f"incomplete diagnostic record: {error}") from error


def compare(ordinary, injected):
    if len(ordinary) != 3 or len(injected) != 3:
        raise ValueError("require three complete paired groups")
    wanted = {label for label, _ in GROUP}
    for group in ordinary + injected:
        if set(group) != wanted:
            raise ValueError("missing or additional diagnostic test family")
    reference = ordinary[0]["oracle"]
    for group in ordinary + injected:
        for key in ("clips", "rounds", "intra_threads", "onnx_runtime"):
            if group["oracle"][key] != reference[key]:
                raise ValueError(f"incomparable oracle protocol: {key}")
    limits = {"oracle": {"load_seconds": 1.20, "candidate_seconds": 1.20},
              "production": {"load_seconds": 1.20, "rss_kib": 1.10, "peak_rss_kib": 1.10},
              "legacy-tract": {"load_seconds": 1.20, "rss_kib": 1.10, "peak_rss_kib": 1.10}}
    ratios = {}
    for label, metrics in limits.items():
        ratios[label] = {}
        for key, limit in metrics.items():
            ratio = statistics.median(positive(b[label][key]) / positive(a[label][key])
                                      for a, b in zip(ordinary, injected))
            if ratio > limit:
                raise ValueError(f"reuse regression: {label}/{key} {ratio:.3f} > {limit}")
            ratios[label][key] = ratio
    return ratios


def qualify(ordinary, injected, copied, ordinary_witness, output):
    """Run only the extra diagnostic inside the existing comparator worktrees.

    The ordinary witness must be captured by runtime_witness in the actual
    Cargo listing invocation in this same run, never reconstructed. None for
    its library_path means a witnessed unset variable.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    budget = Budget()
    report = {"status": "incomplete", "ordinary": [], "injected": [],
              "identity": {"ordinary": ordinary, "injected": injected}}
    receipt = output / "report.json"

    def save():
        receipt.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    def command(args, env, name, cwd=None):
        try:
            result = subprocess.run(args, cwd=cwd or ordinary["source"], env=env, text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    timeout=budget.timeout(), check=False)
        except subprocess.TimeoutExpired as error:
            partial = error.stdout or b""
            (output / name).write_bytes(partial.encode() if isinstance(partial, str) else partial)
            raise
        (output / name).write_text(result.stdout)
        result.check_returncode()
        return result.stdout

    save()
    try:
        old, original, new = verify_roles(ordinary, injected, copied, budget)
        ordinary_library_path = verify_witness(ordinary_witness, ordinary, old)
        report["ordinary_runtime_witness"] = ordinary_witness
        env = dict(os.environ)
        for name in ("POLYVOICE_SESSION_POOL_SIZE", "POLYVOICE_INTRA_THREADS",
                     "LD_PRELOAD", "LD_AUDIT", "ORT_DYLIB_PATH",
                     "GIGASTT_SPEAKER_RESOURCE_BACKEND"):
            if name in env:
                raise ValueError(f"unexpected diagnostic environment override: {name}")
        old_env = dict(env)
        if ordinary_library_path is None:
            old_env.pop("LD_LIBRARY_PATH", None)
        elif isinstance(ordinary_library_path, str):
            old_env["LD_LIBRARY_PATH"] = ordinary_library_path
        else:
            raise ValueError("invalid ordinary runtime library path witness")
        model = Path(env["HOME"]) / ".gigastt/models/wespeaker_resnet34.onnx"
        if file_digest(model) != MODEL_SHA:
            raise ValueError("model fingerprint differs from pinned oracle")
        report["model_sha256"] = MODEL_SHA
        binaries = {"ordinary": old, "injected": new}
        environments = {"ordinary": old_env, "injected": env}
        working_dirs = {"ordinary": ordinary_witness["cwd"], "injected": ordinary["source"]}
        pins = {side: file_digest(binary) for side, binary in binaries.items()}
        closure = {label: parse_linkage(command(["ldd", str(binary)], role_env,
                                                f"{label}-linkage.log",
                                                working_dirs["ordinary" if label == "ordinary" else "injected"]))
                   for label, binary, role_env in (("ordinary", old, old_env),
                                                   ("original", original, env),
                                                   ("injected", new, env))}
        if closure["ordinary"] != closure["injected"] or closure["original"] != closure["injected"]:
            raise ValueError("dynamic dependency resolution differs between executable roles")
        report["dynamic_closure"] = closure
        for side, binary in binaries.items():
            for test in (ORACLE, RESOURCE):
                listing = command([str(binary), test, "--ignored", "--exact", "--list"],
                                  environments[side], f"{side}-{test.split('::')[-1]}-list.log", working_dirs[side])
                verify_listing(listing, test)
        for side in binaries:
            report[side] = [{}, {}, {}]
        for round_index, side, label, test in schedule():
            binary = binaries[side]
            if file_digest(binary) != pins[side]:
                raise ValueError("test executable changed during diagnostic")
            role_env = dict(environments[side])
            if label != "oracle":
                role_env["GIGASTT_SPEAKER_RESOURCE_BACKEND"] = label
            output_text = command([str(binary), test, "--ignored", "--exact", "--test-threads=1",
                                   "--nocapture"], role_env, f"{round_index}-{side}-{label}.log", working_dirs[side])
            report[side][round_index][label] = parse_log(output_text, label)
            save()
        verify_roles(ordinary, injected, copied, budget)
        for side in closure.values():
            for entry in side.values():
                if file_digest(Path(entry["path"])) != entry["sha256"]:
                    raise ValueError("runtime library changed during diagnostic")
        if file_digest(model) != MODEL_SHA:
            raise ValueError("model changed during diagnostic")
        budget.timeout()
        report["ratios"] = compare(report["ordinary"], report["injected"])
        report["status"] = "pass"
        save()
        return report
    except Exception as error:
        report["status"] = "failed"
        report["error"] = str(error)
        save()
        raise
