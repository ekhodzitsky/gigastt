"""One fixed-work raw PCMU session; two sessions use inverse DSO load order."""

import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import struct
import sys
import time

ORDERS = {
    "base-first": ("a", "b", "aa", "bb"),
    "candidate-first": ("bb", "aa", "b", "a"),
}
CONTROLS = {
    "base-pointer": ("a", "a", 4, 4),
    "candidate-pointer": ("b", "b", 4, 4),
    "base-inode": ("a", "aa", 4, 4),
    "candidate-inode": ("b", "bb", 4, 4),
    "added-work": ("a", "a", 4, 5),
}
CLOCKS = ("wall", "cpu")
BLOCKS = 12
BOOTSTRAP_DRAWS = 8192
LOWER, UPPER = 0.95, 1.05
PCM_SAMPLES = 47_996
PCM_SHA256 = "cc13c84776d6bde9fd5fc1d06edd65233bead9c09de3c012eb0e1f23442bfec3"


class DiagnosticError(RuntimeError):
    """A bounded diagnostic message with no environment-dependent paths."""


def require(condition, message):
    if not condition:
        raise DiagnosticError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def mapped_identity(address):
    for line in Path("/proc/self/maps").read_text().splitlines():
        region, flags, _, device, inode, *names = line.split(maxsplit=5)
        start, end = (int(part, 16) for part in region.split("-"))
        if start <= address < end and "x" in flags and names:
            major, minor = (int(part, 16) for part in device.split(":"))
            return Path(names[0]).resolve(strict=True), os.makedev(major, minor), int(inode)
    raise DiagnosticError("unmapped diagnostic symbol")


class Library:
    def __init__(self, path, expected):
        self.path = path.resolve(strict=True)
        self.expected = expected
        require(sha(self.path) == expected, "incorrect library hash")
        stat = self.path.stat()
        self.inode = (stat.st_dev, stat.st_ino)
        self.handle = ctypes.CDLL(str(self.path), mode=os.RTLD_LOCAL | os.RTLD_NOW)
        self.addresses = []
        for name, arguments, result in (
            ("run", [ctypes.c_uint32], ctypes.c_int32),
            ("len", [], ctypes.c_int32),
            ("bits", [ctypes.c_uint32], ctypes.c_uint64),
        ):
            function = getattr(self.handle, f"g711_pair_{name}")
            function.argtypes = arguments
            function.restype = result
            address = ctypes.cast(function, ctypes.c_void_p).value
            require(address and mapped_identity(address) == (self.path, *self.inode),
                    "diagnostic symbol mapped to the wrong file")
            self.addresses.append(address)
            setattr(self, name, function)

    def oracle(self):
        require(self.len() == PCM_SAMPLES, "incorrect PCM length")
        output = bytearray(PCM_SAMPLES * 4)
        for index in range(PCM_SAMPLES):
            bits = self.bits(index)
            require(bits <= 0xFFFFFFFF and bits & 0x7F800000 != 0x7F800000,
                    "non-finite or invalid PCM bits")
            struct.pack_into("<I", output, index * 4, bits)
        require(hashlib.sha256(output).hexdigest() == PCM_SHA256, "incorrect PCM hash")
        require(self.bits(PCM_SAMPLES) == 2**64 - 1, "invalid PCM index was accepted")
        require(self.run(0) == -1 and self.run(65) == -1, "invalid call count was accepted")
        require(self.run(1) == 1, "normal raw PCMU decode failed")
        return {"samples": PCM_SAMPLES, "sha256": PCM_SHA256}

    def recheck(self):
        require(sha(self.path) == self.expected, "loaded file changed")
        require(all(mapped_identity(address) == (self.path, *self.inode)
                    for address in self.addresses), "loaded mapping changed")


def bootstrap(ratios):
    require(len(ratios) == BLOCKS and all(math.isfinite(x) and x > 0 for x in ratios),
            "invalid paired ratio series")
    rng = random.Random(1596520672)
    drawn = sorted(statistics.median(rng.choices(ratios, k=BLOCKS))
                   for _ in range(BOOTSTRAP_DRAWS))
    return (drawn[BOOTSTRAP_DRAWS * 25 // 1000], statistics.median(ratios),
            drawn[BOOTSTRAP_DRAWS * 975 // 1000])


def intervals(totals):
    return {clock: bootstrap([block[1][index] / block[0][index] for block in totals])
            for index, clock in enumerate(CLOCKS)}


def both_inside(estimates):
    return all(LOWER <= interval[0] and interval[2] <= UPPER
               for interval in estimates.values())


def decide(estimates, name):
    if name == "added-work":
        return all(interval[0] > UPPER for interval in estimates.values())
    if name != "treatment":
        return both_inside(estimates)
    if both_inside(estimates):
        return "WITHIN_MARGIN"
    if all(interval[0] > UPPER for interval in estimates.values()):
        return "ABOVE_FIVE_PERCENT"
    if all(interval[2] < LOWER for interval in estimates.values()):
        return "FASTER_THAN_FIVE_PERCENT"
    return "MIXED_OR_WIDE_INTERVAL"


def sample(library, calls):
    wall_start = time.perf_counter_ns()
    cpu_start = time.process_time_ns()
    completed = library.run(calls)
    cpu = time.process_time_ns() - cpu_start
    wall = time.perf_counter_ns() - wall_start
    require(completed == calls and min(cpu, wall) > 0, "incomplete timed work")
    return wall, cpu


def measure(name, pair, libraries, flipped, emit):
    aliases, calls = pair[:2], pair[2:]
    totals = []
    for block in range(BLOCKS):
        order = (1, 0, 0, 1) if (block % 2 == 0) == flipped else (0, 1, 1, 0)
        total = [[0, 0], [0, 0]]
        for slot, arm in enumerate(order):
            timing = sample(libraries[aliases[arm]], calls[arm])
            emit("sample", name=name, block=block, slot=slot, arm=arm,
                 library=aliases[arm], calls=calls[arm], wall_ns=timing[0], cpu_ns=timing[1])
            for index, duration in enumerate(timing):
                total[arm][index] += duration
        totals.append(total)
    result = intervals(totals)
    outcome = decide(result, name)
    emit("estimate", name=name, intervals=result, outcome=outcome)
    return outcome


def session(args):
    def emit(kind, **data):
        print(json.dumps({"kind": kind, "session": args.order, **data},
                         sort_keys=True, allow_nan=False), flush=True)

    paths = json.loads(args.libraries.read_text())
    require(set(paths) == set(ORDERS[args.order]), "incorrect library list")
    os.sched_setaffinity(0, {args.cpu})
    order = ORDERS[args.order]
    libraries = {name: Library(Path(paths[name]["path"]), paths[name]["sha256"])
                 for name in order}
    require(len({lib.inode for lib in libraries.values()}) == 4, "duplicate library inode")
    require(len({address for lib in libraries.values() for address in lib.addresses}) == 12,
            "duplicate library symbol address")
    for left, right in (("a", "aa"), ("b", "bb")):
        require(libraries[left].expected == libraries[right].expected, "wrong duplicate role")
    oracles = {name: libraries[name].oracle() for name in order}
    emit("preflight", cpu=args.cpu, order=order, pcm=oracles, affinity=sorted(os.sched_getaffinity(0)),
         role_libraries_identical=libraries["a"].expected == libraries["b"].expected)
    flipped = args.order == "candidate-first"
    controls = list(CONTROLS)
    if flipped:
        controls = list(reversed(controls[:-1])) + controls[-1:]
    for name in controls:
        require(measure(name, CONTROLS[name], libraries, flipped, emit), f"control failed: {name}")
    emit("controls_passed")
    require(sys.stdin.readline() == "treatment\n", "treatment was not authorized")
    measure("treatment", ("a", "b", 4, 4), libraries, flipped, emit)
    for name in order:
        libraries[name].recheck()
    emit("complete")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--libraries", type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--order", choices=ORDERS, required=True)
    args = parser.parse_args()
    try:
        session(args)
    except Exception as error:
        detail = str(error) if isinstance(error, DiagnosticError) else type(error).__name__
        print(json.dumps({"kind": "failure", "session": args.order, "detail": detail}), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
