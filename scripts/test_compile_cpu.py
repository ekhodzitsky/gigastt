import errno
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import compile_cpu

SPIN = "import time\nend=time.process_time()+0.12\nwhile time.process_time()<end: pass"
PREFIX = "CRITERION_COMPILE_CPU_V1 "
MARKER_KEYS = {
    "phase", "role", "scope", "wall_us", "returncode", "scope_result", "child_user_us", "child_system_us",
    "excluded_guard_child_us", "affinity_cpus", "visible_capacity_millicpu", "leaf_cgroup_cpu_delta",
}


def child(mode):
    args = [sys.executable, "-c", "import sys; sys.exit(7)"]
    if mode == "descendant":
        args = [sys.executable, "-c", f"import subprocess,sys; subprocess.run([sys.executable,'-c',{SPIN!r}],check=True)"]
    if mode in ("overlay", "cancel"):
        args = [sys.executable, "-c", "import time; time.sleep(10 if __import__('sys').argv[1]=='cancel' else .22)", mode]
    with compile_cpu.compile_cpu("tokenizer-overlay" if mode in ("overlay","cancel") else "criterion-bench", "base") as probe:
        if mode in ("overlay", "cancel"):
            failure = RuntimeError("resource guard cancellation")
            with subprocess.Popen(args, start_new_session=True) as proc:
                probe.observe(proc)
                try:
                    if mode=="cancel":
                        raise failure
                    def guard():
                        return subprocess.run([sys.executable,"-c",SPIN],check=True)
                    probe.guard(guard)
                    proc.wait(timeout=2)
                finally:
                    if proc.poll() is None:
                        os.killpg(proc.pid,signal.SIGTERM)
                        proc.wait(timeout=2)
                    if mode=="overlay":
                        probe.finish()
        else:
            result = subprocess.run(args, stdout=subprocess.PIPE, text=True)
            probe.observe(result)
    if mode == "failure":
        raise SystemExit(result.returncode)


@unittest.skipUnless(sys.platform == "linux", "Linux CPU accounting")
class ProbeTests(unittest.TestCase):
    def invoke(self, mode, rc=0, *, active=True):
        env = {**os.environ, compile_cpu.ENABLED: "1" if active else "0"}
        proc = subprocess.run([sys.executable,"-B",__file__,mode],env=env,
                              capture_output=True,text=True,timeout=5)
        self.assertEqual(proc.returncode,rc,proc.stderr)
        self.assertEqual(proc.stdout,"")
        rows = [line.removeprefix(PREFIX) for line in proc.stderr.splitlines() if line.startswith(PREFIX)]
        self.assertEqual(len(rows),int(active))
        if active:
            receipt = json.loads(rows[0])
            self.assertEqual(set(receipt), MARKER_KEYS)
            self.assertNotIn("/",rows[0])
            return receipt,proc.stderr
        return None,proc.stderr

    def test_waited_grandchild(self):
        row,_ = self.invoke("descendant")
        self.assertEqual(row["returncode"],0)
        self.assertGreater(row["child_user_us"] + row["child_system_us"],100_000)
        self.assertGreater(row["wall_us"],120_000)

    def test_sleep_and_guard_exclusion(self):
        row,_ = self.invoke("overlay")
        self.assertEqual(row["returncode"],0)
        self.assertGreater(row["wall_us"],200_000)
        self.assertGreater(row["excluded_guard_child_us"],100_000)
        self.assertLess(row["child_user_us"]+row["child_system_us"],90_000)

    def test_failure_bypasses_no_exit(self):
        row,_ = self.invoke("failure",7)
        self.assertEqual(row["returncode"],7)

    def test_group_cancellation(self):
        row,stderr = self.invoke("cancel",1)
        self.assertEqual(row["returncode"],-signal.SIGTERM)
        self.assertEqual(row["scope_result"],"raised")
        self.assertIn("RuntimeError: resource guard cancellation",stderr)

    def test_disabled_keeps_exit(self):
        self.assertEqual(self.invoke("failure",7,active=False),(None,""))

    def test_quota_ancestors_and_unknown(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            parent = root/"parent"
            leaf = parent/"leaf"
            leaf.mkdir(parents=True)
            (leaf/"cpu.max").write_text("400000 100000")
            (parent/"cpu.max").write_text("250000 100000")
            (leaf/"cpu.stat").write_text("usage_usec 91242\nnr_throttled 2\nthrottled_usec 11\n")
            result = compile_cpu.group_cpu(leaf,root,8)
            self.assertEqual(result["visible_capacity_millicpu"],2500)
            self.assertEqual(result["cgroup_cpu"],{"usage_usec":91242,"nr_throttled":2,"throttled_usec":11})
            (parent/"cpu.max").unlink()
            self.assertIsNone(compile_cpu.group_cpu(leaf,root,8)["visible_capacity_millicpu"])
            (parent/"cpu.max").write_text("bad")
            self.assertIsNone(compile_cpu.group_cpu(leaf,root,8)["visible_capacity_millicpu"])

    def test_actual_closed_stderr_keeps_child_status(self):
        env = {**os.environ, compile_cpu.ENABLED: "1"}
        for mode, code in (("descendant", 0), ("failure", 7)):
            read_fd, write_fd = os.pipe()
            os.close(read_fd)
            try:
                proc = subprocess.run([sys.executable,"-B",__file__,mode], env=env,
                                      stdout=subprocess.PIPE,stderr=write_fd,timeout=5)
            finally:
                os.close(write_fd)
            self.assertEqual(proc.returncode,code)
            self.assertEqual(proc.stdout,b"")

    def test_telemetry_sink_does_not_replace_failure(self):
        with patch.dict(os.environ,{compile_cpu.ENABLED:"1"}), patch.object(
            compile_cpu.os,"write",side_effect=OSError(errno.EPIPE,"test broken sink")
        ):
            exc = RuntimeError("original guard")
            try:
                with compile_cpu.compile_cpu("criterion-bench","base"):
                    raise exc
            except RuntimeError as caught:
                self.assertIs(caught,exc)
            else:
                self.fail("original exception missing")


if __name__ == "__main__":
    if len(sys.argv)>1:
        child(sys.argv[1])
    else:
        unittest.main(verbosity=2)
