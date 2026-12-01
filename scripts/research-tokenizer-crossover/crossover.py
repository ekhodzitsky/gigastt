"""Trusted diagnostic-only driver. No changes to the protected Criterion gate."""
import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time

LENGTHS = (64, 1024)
BATCHES = {64: 4096, 1024: 256}
BLOCKS = 24
T95_DF23 = 2.06865761041904
CONTRASTS = ("same_pointer", "duplicate", "revision", "slowdown")
METRICS = ("wall_ns", "thread_ns")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def oracle(length):
    tokens = [chr(ch) for ch in range(ord("а"), ord("я") + 1)]
    tokens += ["▁привет", "▁мир", "▁", "<unk>", "<blk>"]
    rng = 0xDEADBEEF
    pieces = []
    for _ in range(length):
        rng = (rng * 1664525 + 1013904223) & 0xFFFFFFFF
        piece = tokens[rng % len(tokens)]
        if piece not in ("<unk>", "<blk>"):
            pieces.append(piece)
    return "".join(pieces).replace("▁", " ").strip().encode()


def mapped_file(address):
    for row in Path("/proc/self/maps").read_text().splitlines():
        region, perms, _, _, _, *path = row.split(maxsplit=5)
        start, stop = (int(s, 16) for s in region.split("-"))
        if start <= address < stop and "x" in perms and path:
            return Path(path[0]).resolve(strict=True)
    raise RuntimeError("function address not in an executable file mapping")


class Library:
    def __init__(self, path, expected_hash):
        self.path = path.resolve(strict=True)
        if digest(self.path) != expected_hash:
            raise RuntimeError("library identity changed")
        self.handle = ctypes.CDLL(str(self.path), mode=os.RTLD_NOW | os.RTLD_LOCAL)
        bindings = {
            "vocab": ([], ctypes.c_uint32),
            "output_len": ([ctypes.c_uint32], ctypes.c_int32),
            "output_byte": ([ctypes.c_uint32, ctypes.c_uint32], ctypes.c_int32),
            "run": ([ctypes.c_uint32] * 3, ctypes.c_int32),
        }
        for name, (args, result) in bindings.items():
            func = getattr(self.handle, f"crossover_{name}")
            func.argtypes, func.restype = args, result
            addr = ctypes.cast(func, ctypes.c_void_p).value
            if not addr or mapped_file(addr) != self.path:
                raise RuntimeError("symbol from wrong dynamic module")
            setattr(self, name, func)
        self.address = ctypes.cast(self.run, ctypes.c_void_p).value

    def verify(self):
        if self.vocab() != 37:
            raise RuntimeError("unexpected synthetic vocabulary")
        for length in LENGTHS:
            expected = oracle(length)
            if self.output_len(length) != len(expected):
                raise RuntimeError("wrong decode output length")
            got = bytes(self.output_byte(length, index) for index in range(len(expected)))
            if got != expected or self.output_byte(length, len(got)) != -1:
                raise RuntimeError("wrong decode output")
            if self.run(length, 4, 0) != 4 or self.run(length, 4, 4) != 5:
                raise RuntimeError("work count mismatch")
        if (self.run(0, 4, 0), self.run(64, 0, 0), self.run(64, 4097, 0),
                self.run(64, 4, 3), self.output_len(0)) != (-1,) * 5:
            raise RuntimeError("invalid-work rejection failed")


def plan(session):
    if session not in (0, 1):
        raise ValueError("invalid session")
    for index in range(BLOCKS):
        # Rotate contrast order deterministically; reverse second session.
        contrast_order = CONTRASTS[index % 4:] + CONTRASTS[:index % 4]
        if session:
            contrast_order = contrast_order[::-1]
        lengths = LENGTHS if (index + session) % 2 == 0 else LENGTHS[::-1]
        for contrast in contrast_order:
            for length in lengths:
                labels = "ABBA" if (index + session) % 2 == 0 else "BAAB"
                yield index, contrast, length, labels


def paired_interval(rows, metric):
    # Each adjacent ABBA/BAAB block contributes one log(B/A) contrast.
    if len(rows) != BLOCKS:
        raise RuntimeError("incomplete block series")
    ratios = []
    for row in rows:
        if row["labels"] not in ("ABBA", "BAAB"):
            raise RuntimeError("unbalanced block")
        if len(row["samples"]) != 4:
            raise RuntimeError("incomplete sample block")
        a, b = [], []
        for label, sample in zip(row["labels"], row["samples"], strict=True):
            value = sample[metric]
            if not isinstance(value, int) or value <= 0:
                raise RuntimeError("nonpositive timing")
            (a if label == "A" else b).append(math.log(value))
        ratios.append(statistics.mean(b) - statistics.mean(a))
    mean = statistics.mean(ratios)
    radius = T95_DF23 * statistics.stdev(ratios) / math.sqrt(BLOCKS)
    return [100 * math.expm1(x) for x in (mean - radius, mean, mean + radius)]


def assess(rows, session):
    expected = list(plan(session))
    observed = [(r["block"], r["contrast"], r["length"], r["labels"]) for r in rows]
    if expected != observed:
        raise RuntimeError("schedule mismatch or missing observation")
    for row in rows:
        if len(row["samples"]) != 4:
            raise RuntimeError("incomplete sample block")
        for label, sample in zip(row["labels"], row["samples"], strict=True):
            batches = BATCHES[row["length"]]
            expected_calls = batches + (batches // 4 if
                row["contrast"] == "slowdown" and label == "B" else 0)
            if sample.get("decode_calls") != expected_calls:
                raise RuntimeError("recorded decode count mismatch")
    results = {}
    invalid = []
    for contrast in CONTRASTS:
        for length in LENGTHS:
            cell = [r for r in rows if r["contrast"] == contrast and r["length"] == length]
            for metric in METRICS:
                lo, avg, hi = paired_interval(cell, metric)
                result = [lo, avg, hi]
                key = f"{contrast}/{length}/{metric}"
                results[key] = result
                if contrast in ("same_pointer", "duplicate") and not (-5 <= lo <= hi <= 5):
                    invalid.append(key)
                if contrast == "slowdown" and not lo > 5:
                    invalid.append(key)
    return {"results_percent": results, "invalid_controls": invalid,
            "qualification": "diagnostic-only", "control_pass": not invalid}


def sample(lib, length, extra):
    batches = BATCHES[length]
    wall_start = time.perf_counter_ns()
    thread_start = time.thread_time_ns()
    actual = lib.run(length, batches, extra)
    thread_end = time.thread_time_ns()
    wall_end = time.perf_counter_ns()
    if actual != batches + (batches // 4 if extra else 0):
        raise RuntimeError("unexpected number of actual decode calls")
    return {"wall_ns": wall_end - wall_start, "thread_ns": thread_end - thread_start,
            "decode_calls": actual}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", type=int, choices=(0, 1), required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--duplicate", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--base-sha", required=True)
    parser.add_argument("--candidate-sha", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    options = parser.parse_args()
    libs = [Library(path, sha) for path, sha in ((options.base, options.base_sha),
             (options.duplicate, options.base_sha), (options.candidate, options.candidate_sha))]
    if len({lib.address for lib in libs}) != 3 or len({
            (lib.path.stat().st_dev, lib.path.stat().st_ino) for lib in libs}) != 3:
        raise RuntimeError("three distinct dynamic module instances required")
    for lib in libs:
        lib.verify()
    if options.verify_only:
        return
    # Use one scheduler-assigned logical CPU for this process; this is not
    # an exclusive physical reservation and does not qualify TASK173.
    allowed = os.sched_getaffinity(0)
    if len(allowed) < 1:
        raise RuntimeError("no allowed CPU")
    cpu = min(allowed)
    os.sched_setaffinity(0, {cpu})
    base, duplicate, candidate = libs
    arms = {"same_pointer": ((base, 0), (base, 0)),
            "duplicate": ((base, 0), (duplicate, 0)),
            "revision": ((base, 0), (candidate, 0)),
            "slowdown": ((base, 0), (base, 4))}
    rows = []
    with options.output.open("x") as output:
        output.write(json.dumps({"session": options.session, "cpu": cpu,
            "library_addresses": [lib.address for lib in libs],
            "base_sha": options.base_sha, "candidate_sha": options.candidate_sha,
            "allowed_cpus": sorted(allowed)}) + "\n")
        output.flush()
        for lib in libs:
            for length in LENGTHS:
                for _ in range(2):
                    if lib.run(length, BATCHES[length], 0) != BATCHES[length]:
                        raise RuntimeError("warmup call mismatch")
        for index, contrast, length, labels in plan(options.session):
            samples = []
            for label in labels:
                lib, extra = arms[contrast][label == "B"]
                samples.append(sample(lib, length, extra))
            row = {"block": index, "contrast": contrast, "length": length,
                   "labels": labels, "samples": samples}
            rows.append(row)
            output.write(json.dumps(row) + "\n")
            output.flush()
        output.write(json.dumps(assess(rows, options.session)) + "\n")


if __name__ == "__main__":
    main()
