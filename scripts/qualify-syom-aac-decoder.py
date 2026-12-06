#!/usr/bin/env python3
"""Fail-closed orchestration of the frozen two-campaign AAC decoder comparison."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import time

CPU = 1
FIXTURES = {
    "speech0.m4a": "e7f0f3ee0300ca9951e22ca79a4ee0a22619eba37b56f208d4f644cd24781f13",
    "lc.adts": "6d3e903bdfe47d9e1cf7502132bae8a9f6cdf2992493d99541acf94c6bc6b596",
    "long-stereo.m4a": "020cca4fdb044c9daf0c74f7d35fa03ef3392af5e7a2ae0f5d8051f7a8edd328",
}
SOURCE_SHA = "500d2e88a1634ee766fec46f83cb903f3a1c276b2cedb36f11db800a1c4c14d0"
RUNNER_SHA = "effe2ab6eae604ee36dc2b9da083feea86dece0ec03a15b5ed9d00cd9a72a0cb"
PROBE_SHA = "1d6aafc24a32ce50e5e752b617dc50781c6739c616ae07e0a5b50f2050f09ba1"
FFMPEG_SHA = "e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99"
ORT_SHA = "184360cecb39400bc59f98269ed179f4925bf75dd11be084604f4070edbf1493"
REVISIONS = {"baseline": "648122b47ffc5cb29c142c621b8619bd66174357",
             "candidate": "697038547d8f6bdf567fbf2a91a7565eb549a46b"}
LOCKS = {"baseline": "082686628545335df42d8d6d3c2fb689ca4026a5915b6db75bf7058d7bafd61b",
         "candidate": "47433482232d1c63beab90298fcab34a3adf8ce06f61668ccb82344bec8a8826"}


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def expect(path, expected):
    require(sha(path) == expected, f"identity mismatch: {path.name}")
    return expected


def record(root, name, data):
    path = root / "evidence" / name
    # A single attempt owns each result; never overwrite earlier evidence.
    with path.open("x") as output:
        json.dump(data, output, indent=2, allow_nan=False)
        output.write("\n")


def runner(root):
    path = root / "tools" / "compare-aac-decoders.py"
    expect(path, RUNNER_SHA)
    spec = importlib.util.spec_from_file_location("frozen_aac", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare_fixtures(root):
    source = root / "baseline" / "crates/gigastt/tests/fixtures/golos_00.wav"
    expect(source, SOURCE_SHA)
    expect(root / "tools" / "ffmpeg", FFMPEG_SHA)
    runner(root).prepare(root / "baseline", root / "fixtures")
    observed = {name: sha(root / "fixtures" / name) for name in FIXTURES}
    record(root, "fixtures.json", {"source_sha256": SOURCE_SHA,
           "ffmpeg_sha256": FFMPEG_SHA, "download_archive_sha256": sha(root / "tools" / "ffmpeg.tar.xz"),
           "expected_sha256": FIXTURES, "actual_sha256": observed})
    require(observed == FIXTURES, "historical fixture identity not reproduced")


def binary(root, label):
    return root / f"{label}-target" / "release/examples/aac_probe"


def attest(root, label):
    src = root / label
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=src, text=True).strip()
    require(revision == REVISIONS[label], "source revision mismatch")
    tree = subprocess.check_output(["git", "rev-parse", "HEAD^{tree}"], cwd=src, text=True).strip()
    lock_sha = expect(src / "Cargo.lock", LOCKS[label])
    expect(src / "crates/gigastt-core/examples/aac_probe.rs", PROBE_SHA)
    outputs = list((root / f"{label}-target").glob("release/build/ort-sys-*/output"))
    require(len(outputs) == 1, "ambiguous ORT build receipt")
    receipt = outputs[0].read_text()
    require("cargo:rustc-link-lib=static=onnxruntime" in receipt.splitlines(), "not statically linked ORT")
    archives = [Path(line.removeprefix("cargo:rustc-link-search=native=")) / "libonnxruntime.a"
                for line in receipt.splitlines() if line.startswith("cargo:rustc-link-search=native=")]
    archives = [p for p in archives if p.is_file()]
    require(len(archives) == 1, "ambiguous native archive")
    archive_sha = expect(archives[0], ORT_SHA)
    rustc = subprocess.check_output(["rustc", "+1.98.1", "-vV"], text=True).strip()
    require("release: 1.98.1" in rustc.splitlines(), "toolchain mismatch")
    result = {"source_commit": revision, "source_tree": tree, "cargo_lock_sha256": lock_sha,
              "binary_sha256": sha(binary(root, label)), "ort_archive_sha256": archive_sha,
              "ort_build_receipt_sha256": sha(outputs[0]), "rustc": rustc, "profile": "release",
              "probe_sha256": PROBE_SHA, "features": ["default"] + (["extended-aac"] if label == "candidate" else [])}
    record(root, f"{label}-build.json", result)


def parse_cpu_set(value):
    cpus = set()
    for item in value.strip().split(","):
        pair = item.split("-")
        require(len(pair) <= 2 and all(p.isdigit() for p in pair), "invalid CPU set")
        lo, hi = int(pair[0]), int(pair[-1])
        require(lo <= hi, "invalid CPU range")
        cpus.update(range(lo, hi + 1))
    return cpus


def cpu_snapshot(cpus):
    counters = {}
    for line in Path("/proc/stat").read_text().splitlines():
        fields = line.split()
        if fields and re.fullmatch(r"cpu\d+", fields[0]):
            cpu = int(fields[0][3:])
            if cpu in cpus:
                # User and nice already include guest time. iowait is not idle:
                # retaining it as busy makes admission more conservative.
                numbers = [int(x) for x in fields[1:9]]
                require(len(numbers) == 8, "incomplete CPU counters")
                counters[cpu] = (sum(numbers), numbers[3])
    require(set(counters) == cpus, "missing CPU counters")
    return counters


def busy_fraction(before, after):
    require(set(before) == set(after), "CPU topology changed")
    result = {}
    for cpu, (total, idle) in before.items():
        delta, idle_delta = after[cpu][0] - total, after[cpu][1] - idle
        require(delta > 0 and 0 <= idle_delta <= delta, "invalid CPU counter deltas")
        result[cpu] = (delta - idle_delta) / delta
    return result


def psi_avg10():
    match = re.search(r"(?m)^some avg10=(\d+\.\d+)", Path("/proc/pressure/cpu").read_text())
    require(match is not None, "missing CPU pressure telemetry")
    return float(match[1])


def preflight(root, campaign):
    allowed = set(os.sched_getaffinity(0))
    require(CPU in allowed, "preregistered logical CPU unavailable")
    siblings = parse_cpu_set(Path(f"/sys/devices/system/cpu/cpu{CPU}/topology/thread_siblings_list").read_text())
    require(CPU in siblings, "invalid sibling topology")
    attempts = []
    for _ in range(3):
        before, psi_before = cpu_snapshot(siblings), psi_avg10()
        time.sleep(10)
        busy, psi_after = busy_fraction(before, cpu_snapshot(siblings)), psi_avg10()
        good = all(value < 0.10 for value in busy.values()) and max(psi_before, psi_after) < 1.0
        attempts.append({"busy_fraction": busy, "psi_avg10_before": psi_before,
                         "psi_avg10_after": psi_after, "pass": good})
        if good:
            break
    admitted = attempts[-1]["pass"]
    record(root, f"campaign-{campaign}-preflight.json", {"selected_logical_cpu": CPU,
           "visible_siblings": sorted(siblings), "allowed": sorted(allowed),
           "attempts": attempts, "admitted": admitted, "physical_isolation_claimed": False})
    require(admitted, "bounded quiet preflight rejected")
    return siblings


def verify_report(module, report, hashes):
    require(report["cpu_affinity"] == [CPU], "measurement affinity mismatch")
    require(report["binary_sha256"] == hashes, "measurement binary identity mismatch")
    require(report["fixture_sha256"] == FIXTURES, "measurement fixture identities mismatch")
    result = module.compare(report["results"])
    require(result == report["summary"], "measurement summary mismatch")
    return all(case["latency_pass"] for case in result.values())


def sanitize_report(module, report, hashes, raw_hash):
    # Re-evaluate the unchanged historical policy before deriving public evidence.
    passed = verify_report(module, report, hashes)
    cases = {}
    for name, pairs in report["results"].items():
        ratios = [statistics.median(c["seconds"]) / statistics.median(b["seconds"])
                  for b, c in zip(pairs["base"], pairs["candidate"], strict=True)]
        case = report["summary"][name]
        require(len(ratios) == 7 and statistics.median(ratios) == case["median_paired_time_ratio"],
                "derived paired medians do not match frozen comparison")
        cases[name] = {"paired_median_ratios": ratios,
                       "median_peak_rss_kib": case["median_peak_rss_kib"],
                       "median_paired_time_ratio": case["median_paired_time_ratio"],
                       "latency_pass": case["latency_pass"]}
    return {"raw_report_sha256": raw_hash, "cpu_affinity": report["cpu_affinity"],
            "binary_sha256": hashes, "fixture_sha256": FIXTURES,
            "platform": report["platform"], "cases": cases, "pass": passed}


def run(root):
    module = runner(root)
    metadata = {label: json.loads((root / "evidence" / f"{label}-build.json").read_text()) for label in REVISIONS}
    require(metadata["baseline"]["rustc"] == metadata["candidate"]["rustc"], "compiler mismatch")
    hashes = {"base": metadata["baseline"]["binary_sha256"], "candidate": metadata["candidate"]["binary_sha256"]}
    passes = []
    summary = {"status": "technical_or_preflight_failure", "campaign_passes": passes,
               "runner_sha256": RUNNER_SHA, "logical_cpu": CPU,
               "registration": {"campaigns": 2, "cases_per_campaign": 6, "process_pairs_per_case": 7,
                                "warmup_decodes": 2, "timed_decodes": 7, "maximum_ratio": 1.05},
               "runner_environment": {"image_os": os.getenv("ImageOS"), "image_version": os.getenv("ImageVersion"),
                                      "run_id": os.getenv("GITHUB_RUN_ID"), "run_attempt": os.getenv("GITHUB_RUN_ATTEMPT"),
                                      "workflow_commit": os.getenv("GITHUB_SHA")}}
    try:
        for number in (1, 2):
            expect(binary(root, "baseline"), hashes["base"])
            expect(binary(root, "candidate"), hashes["candidate"])
            for name, expected in FIXTURES.items():
                expect(root / "fixtures" / name, expected)
            siblings = preflight(root, number)
            before, psi_before = cpu_snapshot(siblings), psi_avg10()
            raw = root / f"campaign-{number}.json"
            # Preserve the exact original runner: a performance FAIL must still
            # be followed by the second registered campaign, not a retry.
            command = ["taskset", "--cpu-list", str(CPU), "python3", str(root / "tools/compare-aac-decoders.py"),
                       "--base-probe", str(binary(root, "baseline")), "--candidate-probe", str(binary(root, "candidate")),
                       "--fixtures", str(root / "fixtures"), "--output", str(raw)]
            try:
                result = subprocess.run(command, capture_output=True, timeout=200)
            finally:
                # Includes the measured workload itself. Informational context,
                # not a new acceptance threshold or evidence of exclusive CPU.
                record(root, f"campaign-{number}-context.json", {
                    "busy_fraction_including_workload": busy_fraction(before, cpu_snapshot(siblings)),
                    "psi_avg10_before": psi_before, "psi_avg10_after": psi_avg10(),
                })
            require(raw.exists() and result.returncode in (0, 1), "historical runner incomplete")
            report = json.loads(raw.read_text())
            passed = verify_report(module, report, hashes)
            require(result.returncode == (0 if passed else 1), "historical runner exit mismatch")
            # Raw reports remain in ephemeral runner storage. Publish only
            # derived scalar timing ratios, RSS medians, hashes and verdicts.
            record(root, f"campaign-{number}.json", sanitize_report(module, report, hashes, sha(raw)))
            passes.append(passed)
            print(f"campaign {number}: {'PASS' if passed else 'FAIL'}", flush=True)
            expect(binary(root, "baseline"), hashes["base"])
            expect(binary(root, "candidate"), hashes["candidate"])
            for name, expected in FIXTURES.items():
                expect(root / "fixtures" / name, expected)
        summary["status"] = "pass" if all(passes) else "performance_fail"
    finally:
        record(root, "summary.json", summary)
    return int(summary["status"] != "pass")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare-fixtures", action="store_true")
    group.add_argument("--attest", choices=REVISIONS)
    group.add_argument("--run", action="store_true")
    args = parser.parse_args()
    require(os.getenv("GITHUB_ACTIONS") == "true" and os.getenv("GITHUB_RUN_ATTEMPT") == "1",
            "one first-attempt hosted diagnostic only")
    root = Path(os.environ["RUNNER_TEMP"]) / "syom-aac-qualification"
    if args.prepare_fixtures:
        prepare_fixtures(root)
    elif args.attest:
        attest(root, args.attest)
    else:
        return run(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
