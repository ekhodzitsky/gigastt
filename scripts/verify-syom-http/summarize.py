"""Export only explicitly allowed aggregate evidence from the private runner."""
import json
import math
from pathlib import Path
import sys

from prepare_fixtures import digest
from load_engine import matches, upload_busy

CASE_IDS = tuple(f"golos_{i:02d}-{suffix}" for i in range(15) for suffix in ("wav", "aac")) + ("golos_00-he1", "golos_00-he2")
NAMES = ("baseline", "candidate")
STAGES = ("binding", "oracle-geometry", "oracle-asr", "canary-preflight", "canary",
          "reference-rebind", "load-preflight", "load", "complete")
CANARY_GATES = ("quality", "negative", "health_after", "clean_shutdown", "p95", "p99", "peak_rss")
LOAD_GATES = ("baseline_responses", "baseline_steady_memory", "candidate_responses", "candidate_steady_memory",
              "latency", "client_latency_with_retries", "upload_admission_exercised", "peak_rss",
              "queue-cancel-baseline", "queue-cancel-candidate", "watchdog-baseline", "watchdog-candidate")


def number(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def gates(raw, keys):
    return {k: raw[k] if type(raw.get(k)) is bool else None for k in keys}


def ratio(a, b):
    a, b = number(a), number(b)
    return b / a if a is not None and b is not None and a > 0 else None


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def canary_summary(raw):
    rows = raw.get("cases", [])
    result = {"gates": gates(raw.get("gates", {}), CANARY_GATES),
              "observed_count": len(rows),
              "failed_ids": [row["id"] for row in rows if row.get("id") in CASE_IDS and
                             row.get("quality", {}).get("pass") is not True]}
    result["human_reference_words"] = sum(number(r.get("quality", {}).get("human_reference_words")) or 0 for r in rows)
    for name in (*NAMES, "oracle"):
        result[name + "_errors"] = sum(number(r.get("quality", {}).get(name + "_errors")) or 0 for r in rows)
    result["lost_token_count"] = sum(len(r.get("quality", {}).get("lost_human_token_indices", [])) for r in rows)
    records = raw.get("instances", {})
    if all(n in records for n in NAMES):
        for metric in ("p95", "p99"):
            a, b = (records[n].get("timing_ms", {}).get(metric) for n in NAMES)
            result[metric + "_ratio"] = ratio(a, b)
        result["peak_rss_kib"] = {
            n: int(records[n]["final_memory"]["VmHWM"].split()[0])
            for n in NAMES if "VmHWM" in records[n].get("final_memory", {})
        }
    return result


def memory_kib(record):
    value = record.get("VmRSS")
    parts = value.split() if isinstance(value, str) else []
    return int(parts[0]) if parts and parts[0].isdigit() else None


def fault_summary(raw, expected):
    # Recompute the fault subconditions using the frozen request predicates.
    # No per-request text/hash, job identity or health metadata leaves the runner.
    result = {"pass": raw.get("pass") is True, "timeout_counter": number(raw.get("timeout_counter"))}
    probes = raw.get("probes", [])
    result["post_fault_probes"] = len(probes)
    result["matching_post_fault_probes"] = sum(matches(row, expected) for row in probes) if expected else None
    timeout = raw.get("timeout")
    if timeout is not None:
        result["watchdog_status"] = number(timeout.get("status"))
        result["watchdog_timeout_code_valid"] = timeout.get("code") == "inference_timeout"
        return result
    rejections = raw.get("admission_rejections", [])
    result["admission_rejections"] = len(rejections)
    result["valid_admission_rejections"] = sum(upload_busy(row) for row in rejections)
    queue = raw.get("queue_timeouts", [])
    result["queue_timeouts"] = len(queue)
    result["valid_queue_timeouts"] = sum(row.get("status") == 503 and row.get("code") == "timeout"
                                         and row.get("retry_after") is not None for row in queue)
    held, job = raw.get("held_response", {}), raw.get("holding_job", {})
    result["held_status"] = number(held.get("status"))
    result["holding_job_status"] = number(job.get("status"))
    result["job_equals_held"] = bool(job and held and job.get("text_sha256") is not None and
                                      job.get("text_sha256") == held.get("text_sha256") and
                                      job.get("duration") == held.get("duration"))
    cancels = raw.get("cancellations", [])
    result["cancellations"] = len(cancels)
    result["cancel_mode_counts"] = {mode: sum(row.get("mode") == mode for row in cancels)
                                     for mode in ("disconnect", "read-timeout")}
    recoveries = [number(row.get("recovery", {}).get("wall_ms")) for row in cancels]
    result["cancel_max_recovery_ms"] = max(recoveries) if recoveries and all(x is not None for x in recoveries) else None
    result["valid_cancel_count"] = sum(
        row.get("mode") in ("disconnect", "read-timeout") and
        row.get("observed") == ("TimeoutError" if row.get("mode") == "read-timeout" else "disconnect") and
        recovery is not None and recovery <= 30000 and matches(row["probe"], expected)
        for recovery, row in zip(recoveries, cancels)
    ) if expected else None
    return result


def load_summary(raw, expected):
    result = {"gates": gates(raw.get("gates", {}), LOAD_GATES), "pass": raw.get("pass") is True}
    inst = raw.get("instances", {})
    arms = {n: inst.get("load-" + n, {}) for n in NAMES}
    result["peak_rss_kib"] = {n: number(arms[n].get("peak_rss_kib")) for n in NAMES}
    result["response_count"] = {n: sum(len(b.get("rows", [])) for b in arms[n].get("bursts", [])) for n in NAMES}
    result["response_pass_count"] = {n: sum(row.get("pass") is True for b in arms[n].get("bursts", [])
                                              for row in b.get("rows", [])) for n in NAMES}
    result["retries"] = {n: sum(number(b.get("upload_busy_retries")) or 0 for b in arms[n].get("bursts", [])) for n in NAMES}
    result["steady_growth_kib"] = {}
    for n in NAMES:
        steady = [memory_kib(b.get("memory_after", {})) for b in arms[n].get("bursts", [])[3:]]
        result["steady_growth_kib"][n] = max(steady) - steady[0] if steady and all(x is not None for x in steady) else None
    metrics = ("p95_ms", "p99_ms", "client_p95_ms", "client_p99_ms")
    result["waves"] = {}
    for n in NAMES:
        result["waves"][n] = [
            {**{k:number(b.get(k)) for k in metrics},
             "concurrency": number(b.get("concurrency")),
             "response_count": len(b.get("rows", [])),
             "response_pass_count": sum(row.get("pass") is True for row in b.get("rows", [])),
             "retries": number(b.get("upload_busy_retries")),
             "steady_rss_kib": memory_kib(b.get("memory_after", {}))}
            for b in arms[n].get("bursts", [])
        ]
    result["wave_ratios"] = []
    for index, (a, b) in enumerate(zip(arms["baseline"].get("bursts", []), arms["candidate"].get("bursts", []))):
        row = {k: ratio(a.get(k), b.get(k)) for k in metrics}
        row.update(wave=index + 1, concurrency=number(a.get("concurrency")))
        result["wave_ratios"].append(row)
    result["clean_shutdown"] = {key: inst[key].get("clean_shutdown") is True
                                for key in ("load-baseline", "load-candidate", "queue-cancel-baseline",
                                            "queue-cancel-candidate", "watchdog-baseline", "watchdog-candidate")
                                if key in inst}
    result["faults"] = {}
    for profile in ("queue-cancel", "watchdog"):
        for name in NAMES:
            key = profile + "-" + name
            if key in inst:
                result["faults"][key] = fault_summary(inst[key].get("faults", {}),
                                                     expected.get(name, {}).get("golos_00-aac"))
    return result


def preflight_summary(raw):
    if type(raw) is not list:
        return []
    return [{"pass": sample.get("pass") is True,
             "max_busy_percent": max((number(x) or 0 for x in sample.get("busy_percent", {}).values()), default=None),
             "psi_avg10": number(sample.get("after", {}).get("psi_avg10"))} for sample in raw]


def export(root, status):
    raw = root / "raw"
    summary_path = raw / "summary.json"
    source = read(summary_path)
    result = {
        "exit_status": status,
        "qualified": source.get("qualified") is True and status == 0,
        "correctness": source.get("correctness") is True,
        "stage": source.get("stage") if source.get("stage") in STAGES else "unknown",
        "canary_resource_gates": gates(source.get("canary_resource_gates", {}), ("p95", "p99", "peak_rss")),
        "load_gates": gates(source.get("load_gates", {}), LOAD_GATES),
        "retained_raw_sha256": {},
    }
    # Whitelist fields, never serialize arbitrary response objects or errors.
    # Diagnostic data stays inside the runner. Only aggregate evidence leaves it.
    for name in ("summary.json", "binding.json", "reference.json", "canary/result.json",
                 "load/result.json", "canary-preflight.json", "load-preflight.json"):
        path = raw / name
        if path.is_file():
            result["retained_raw_sha256"][name] = digest(path)
    if (raw / "canary/result.json").is_file():
        result["canary"] = canary_summary(read(raw / "canary/result.json"))
    if (raw / "load/result.json").is_file():
        result["load"] = load_summary(read(raw / "load/result.json"), read(raw / "reference.json").get("expected", {}))
    for label in ("canary", "load"):
        path = raw / f"{label}-preflight.json"
        if path.is_file():
            result[label + "_preflight"] = preflight_summary(read(path))
    if status == 0:
        # A successful exit without all required retained aggregates is not
        # publishable as qualification evidence.
        if not (result["qualified"] and result["correctness"] and result["stage"] == "complete"
                and all(x is True for x in result["canary"]["gates"].values())
                and all(x is True for x in result["load"]["gates"].values())
                and result["load"]["response_count"] == {n:224 for n in NAMES}
                and result["load"]["response_pass_count"] == {n:224 for n in NAMES}
                and result["load"]["clean_shutdown"] == {p + "-" + n:True for p in ("load", "queue-cancel", "watchdog") for n in NAMES}):
            raise ValueError("incomplete successful qualification evidence")
    with (root / "evidence/http-qualification.json").open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    export(Path(sys.argv[1]), int(sys.argv[2]))
