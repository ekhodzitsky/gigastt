#!/usr/bin/env python3
"""One prospective hosted measurement lane, never a complete qualification."""
import os
from pathlib import Path
import shutil

from historical_io import digest
from latency_protocol import NONFAULT_GATES, run_measurement
from qualification_contract import verify_binding
from qualify import (
    arguments, canary, hosted_affinity, make_oracles, preflight, reference_asr, write_json,
)
from summarize import canary_summary, preflight_summary, read


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def measurement_pass(summary):
    """Reject missing, unexpected or non-boolean gates, even on nominal success."""
    gates = summary.get("candidate_load_gates", {})
    return (
        summary.get("qualified") is False
        and summary.get("controls_pass") is True
        and summary.get("candidate_measurement_pass") is True
        and type(gates) is dict
        and set(gates) == set(NONFAULT_GATES)
        and all(value is True for value in gates.values())
        and tuple(summary.get("cohorts", {})) == ("same_binary", "known_http_delay", "candidate")
        and all(row.get("protocol_pass") is True for row in summary["cohorts"].values())
    )


def run(args):
    # Distinct from the historical A/B load/fault qualification. Upstream
    # qualification modules are immutable and reused without calling run_load.
    require(os.environ.get("GITHUB_ACTIONS") == "true"
            and os.environ.get("GITHUB_RUN_ATTEMPT") == "1"
            and args.mode == "hosted", "first hosted attempt only")
    require(not args.out.exists(), "new output directory required")
    args.out.mkdir()
    result = {
        "scope": "hosted balanced HTTP measurement only; separate fault lane required",
        "qualified": False,
        "correctness": False,
        "measurement_pass": False,
        "stage": "binding",
    }
    try:
        identity, cases, _long_path = verify_binding(args)
        write_json(args.out / "binding.json", identity)
        result["stage"] = "oracle-geometry"
        oracles = make_oracles(args, cases, args.out / "geometry")
        cpus, observe = hosted_affinity(args, args.out)
        result["stage"] = "oracle-asr"
        reference = reference_asr(args, cases, oracles, args.out / "independent-reference", cpus)
        result["stage"] = "canary-preflight"
        preflight(cpus, observe, args.out, "canary")
        result["stage"] = "canary"
        recorded = canary(args, cases, reference, args.out / "canary", cpus)
        gates = recorded["gates"]
        result["correctness"] = all(gates.get(k) is True for k in
                                    ("quality", "negative", "health_after", "clean_shutdown"))
        result["canary_resource_gates"] = {k: gates.get(k) is True for k in ("p95", "p99", "peak_rss")}
        require(result["correctness"] and all(result["canary_resource_gates"].values()),
                "original canary gate failed")
        result["stage"] = "reference-rebind"
        require(verify_binding(args)[0] == identity, "binding changed")
        write_json(args.out / "reference.json", {
            "identity": identity, "expected": recorded["expected"],
            "canary_sha256": digest(args.out / "canary/result.json"),
            "scope": "prospective hosted balanced measurement only",
        })
        result["stage"] = "balanced-measurement"
        measurement = run_measurement(args, cases, recorded["expected"],
                                      args.out / "measurement", cpus, observe)
        require(verify_binding(args)[0] == identity, "binding changed")
        # Verify the on-disk summary exactly matches the returned value.
        require(read(args.out / "measurement/measurement-summary.json") == measurement,
                "measurement summary mismatch")
        result["measurement_pass"] = measurement_pass(measurement)
        require(result["measurement_pass"], "prospective controls or candidate gates failed")
        result["stage"] = "complete-measurement-only"
    except Exception as error:
        # The raw diagnostics remain private. Publication does not copy this
        # potentially path-bearing message, nor any request, PCM or server log.
        result["failure"] = f"{type(error).__name__}: {error}"
        result["measurement_pass"] = False
    finally:
        write_json(args.out / "balanced-result.json", result)
    return int(not result["measurement_pass"])


def export(root, status):
    """Allowlisted evidence only. Return false on incomplete/failed measurement."""
    raw = root / "raw"
    evidence = root / "evidence"
    result = read(raw / "balanced-result.json")
    measurement_path = raw / "measurement/measurement-summary.json"
    summary = read(measurement_path)
    passed = (status == 0 and result.get("measurement_pass") is True
              and result.get("correctness") is True and measurement_pass(summary))
    report = {
        "scope": "balanced HTTP measurement only; not complete release qualification",
        "qualified": False, "exit_status": status, "measurement_pass": passed,
        "correctness": result.get("correctness") is True,
        "stage": result.get("stage", "pre-execution"),
        "canary": canary_summary(read(raw / "canary/result.json")),
        "canary_preflight": preflight_summary(read(raw / "canary-preflight.json")),
        "retained_raw_sha256": {},
        "runner": {"image_os": os.getenv("ImageOS"), "image_version": os.getenv("ImageVersion"),
                   "run_id": os.getenv("GITHUB_RUN_ID"), "run_attempt": os.getenv("GITHUB_RUN_ATTEMPT"),
                   "workflow_commit": os.getenv("GITHUB_SHA")},
    }
    for name in ("balanced-result.json", "binding.json", "reference.json", "canary/result.json",
                 "canary-preflight.json", "measurement/measurement-summary.json"):
        path = raw / name
        if path.is_file():
            report["retained_raw_sha256"][name] = digest(path)
    # The separate pinned latency module writes this explicit sanitized
    # aggregate, unlike its private-observations files. Only this one exact
    # path is copied; no recursive upload or raw path is allowed.
    if measurement_path.is_file():
        require(summary.get("qualified") is False, "unexpected complete qualification claim")
        shutil.copyfile(measurement_path, evidence / "measurement-summary.json")
    write_json(evidence / "balanced-qualification.json", report)
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(run(arguments()))
