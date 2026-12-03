"""Optional Linux CPU observations for an existing, sequential Cargo child."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import sys
import time

ENABLED = "GIGASTT_CI_COMPILE_CPU"
PHASES = {"criterion-bench", "tokenizer-overlay"}
CPU_FIELDS = ("usage_usec", "nr_throttled", "throttled_usec")


def unified_group():
    root = Path("/sys/fs/cgroup")
    memberships = [line[3:] for line in Path("/proc/self/cgroup").read_text().splitlines() if line.startswith("0::")]
    mounts = [row.split()[:5] for row in Path("/proc/self/mountinfo").read_text().splitlines()
              if " - cgroup2 " in row and row.split()[4] == str(root)]
    if len(memberships) != 1 or not memberships[0].startswith("/") or len(mounts) != 1 or mounts[0][3] != "/":
        return None
    group = (root / memberships[0].lstrip("/")).resolve()
    return (group, root) if group.is_relative_to(root) else None


def group_cpu(group, root, affinity_count):
    capacity = affinity_count * 1000
    visible = True
    chain = []
    for path in (group, *group.parents):
        if not path.is_relative_to(root):
            break
        try:
            quota = (path / "cpu.max").read_text().split()
        except FileNotFoundError:
            # The root cgroup is inherently unthrottled and has no cpu.max.
            visible &= path == root
            chain.append(None)
            continue
        chain.append(tuple(quota))
        if len(quota) != 2 or not re.fullmatch(r"[1-9][0-9]*", quota[1]):
            visible = False
        elif re.fullmatch(r"[1-9][0-9]*", quota[0]):
            capacity = min(capacity, int(quota[0]) * 1000 // int(quota[1]))
        elif quota[0] != "max":
            visible = False
    values = {}
    for line in (group / "cpu.stat").read_text().splitlines():
        key, value = line.split()
        if key in CPU_FIELDS and re.fullmatch(r"[0-9]+", value):
            values[key] = int(value)
    return {
        "visible_capacity_millicpu": capacity if visible else None,
        "quota_chain": tuple(chain),
        "cgroup_cpu": values,
    }


def group_observation():
    try:
        affinity = frozenset(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = None
    unknown = {"visible_capacity_millicpu": None, "quota_chain": (), "cgroup_cpu": {}}
    membership = None
    try:
        membership = unified_group()
        group = group_cpu(*membership, len(affinity)) if membership is not None and affinity else unknown
    except (OSError, ValueError, RuntimeError):
        group = unknown
    # The identity is retained only in process memory to reject a cgroup move.
    return affinity, membership, group


def delta(before, after):
    return {key: after[key] - before[key] for key in before.keys() & after.keys()
            if after[key] >= before[key]}


class Observation:
    def __init__(self, usage=None):
        self.usage = usage
        self.process = None
        self.guard_cpu = [0.0, 0.0]
        self.ended = None

    def observe(self, process):
        self.process = process

    def guard(self, check):
        # Cargo's handle is still live. Only the synchronous resource check
        # reaps child processes inside this callback.
        if self.usage is None:
            return check()
        try:
            before = self.usage()
        except (OSError, RuntimeError, ValueError):
            self.usage = None
            return check()
        try:
            return check()
        finally:
            try:
                after = self.usage()
                for index in range(2):
                    self.guard_cpu[index] += after[index] - before[index]
            except (OSError, RuntimeError, ValueError):
                self.usage = None

    def finish(self):
        if self.usage is not None and self.ended is None:
            try:
                self.ended = (time.monotonic_ns(), self.usage(), group_observation())
            except (OSError, RuntimeError, ValueError):
                self.usage = None


@contextmanager
def compile_cpu(phase, role):
    """Emit one allowlisted JSON line after the caller's own wait or cleanup."""
    if os.environ.get(ENABLED) != "1" or sys.platform != "linux" or phase not in PHASES or role not in ("base", "candidate"):
        yield Observation()
        return

    try:
        # Imported only on the opt-in telemetry path. Other callers retain portability.
        import resource

        def child_usage():
            usage = resource.getrusage(resource.RUSAGE_CHILDREN)
            return usage.ru_utime, usage.ru_stime

        start_group = group_observation()
        start_cpu = child_usage()
        start = time.monotonic_ns()
    except (ImportError, OSError, RuntimeError, ValueError):
        yield Observation()
        return

    sample = Observation(child_usage)
    status = "raised"
    try:
        yield sample
        status = "returned"
    finally:
        try:
            sample.finish()
            if sample.ended is None:
                raise ValueError("telemetry unavailable")
            finish, final_cpu, final_group = sample.ended
            affinity, membership, cpu = start_group
            same_group = membership is not None and final_group[1] == membership and final_group[0] == affinity
            capacity = cpu["visible_capacity_millicpu"]
            if not same_group or final_group[2]["quota_chain"] != cpu["quota_chain"]:
                capacity = None
            if final_group[2]["visible_capacity_millicpu"] != capacity:
                capacity = None
            output = {
                "phase": phase, "role": role, "scope": "waited_children_excluding_synchronous_guard",
                "wall_us": (finish - start) // 1000, "returncode": getattr(sample.process, "returncode", None),
                "scope_result": status,
                "child_user_us": max(0, round((final_cpu[0] - start_cpu[0] - sample.guard_cpu[0]) * 1_000_000)),
                "child_system_us": max(0, round((final_cpu[1] - start_cpu[1] - sample.guard_cpu[1]) * 1_000_000)),
                "excluded_guard_child_us": round(sum(sample.guard_cpu) * 1_000_000),
                "affinity_cpus": len(affinity) if affinity is not None else None,
                "visible_capacity_millicpu": capacity,
                "leaf_cgroup_cpu_delta": delta(cpu["cgroup_cpu"], final_group[2]["cgroup_cpu"]) if same_group else {},
            }
            wire = "CRITERION_COMPILE_CPU_V1 " + json.dumps(output, sort_keys=True, separators=(",", ":")) + "\n"
            os.write(2, wire.encode("ascii"))
        except (OSError, RuntimeError, ValueError):
            # Optional telemetry cannot replace the original build status or exception.
            pass
