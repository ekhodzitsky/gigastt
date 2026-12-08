"""Model-free fail-closed controls for independent partition receipts."""

from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import tempfile
import unittest

spec = spec_from_file_location("qualification", Path(__file__).with_name("qualify-powerset-static.py"))
q = module_from_spec(spec)
spec.loader.exec_module(q)

BINDING = {"repo_id": q.REPO_ID, "head": "1"*40, "run": 12345, "attempt": 1}


def fixture(lane):
    first, last, _, expected = q.LANES[lane]
    cpu = {"Architecture:": "x86_64", "CPU(s):": "4", "Vendor ID:": "GenuineIntel",
           "Model name:": f"CPU-{lane}", "CPU family:": "6", "Model:": "85",
           "Thread(s) per core:": "2", "Core(s) per socket:": "2", "Socket(s):": "1",
           "Stepping:": "1", "Flags:": "fpu"}
    identity = {"cpu_affinity": [0, 1, 2, 3], "cpu_quotas": ["400000 100000"],
                "source": q.BASE, "tree": q.BASE_TREE, "image": "20261129.15.1",
                "rustc": q.RUSTC, "cargo": "cargo 1.100.1 (3acc79c0c 2026-11-05)",
                "cargo_hack": q.HACK_SHA256, "cache_environment": deepcopy(q.CACHE_ENV),
                "protoc": "libprotoc 3.21", "cpu": cpu, "cc": "gcc", "ld": "ld", "openssl": "3.5"}
    caches = {p: {"files": 3, "sha256": "2"*64} for p in ("target", "registry", "bin")}
    caches.update({"git": None, "crate_metadata": dict.fromkeys((".crates.toml", ".crates2.json")),
                   "config": dict.fromkeys(("config", "config.toml"))})
    return {**BINDING, "lane": lane, "runner_name": f"runner-{lane}",
            "restore": {"key": q.CACHE["key"], "paths": list(q.PATHS), "full_hit": False},
            "state": {"identity": identity, "precompile_caches": caches, "initial_bytes": 100},
            "result": {"elapsed_ms": 20_000, "samples": 3, "peak_bytes": 200,
                       "coverage": {"count": last-first+1, "sha256": expected,
                                    "witnesses": 5 if lane == "first" else 0}}}


class Tests(unittest.TestCase):
    def setUp(self):
        self.rows = {lane: fixture(lane) for lane in q.LANES}

    def aggregate(self, result="success"):
        return q.aggregate({lane: q.canonical(row) for lane, row in self.rows.items()}, BINDING, result)

    def test_valid_heterogeneous_runners(self):
        self.rows["second"]["state"]["identity"]["image"] = "20261201.1.1"
        self.rows["third"]["state"]["precompile_caches"]["target"]["sha256"] = "3"*64
        report = self.aggregate()
        self.assertEqual(report["count"], 873)
        self.assertEqual(report["witnesses"], 5)
        self.assertEqual(report["full_native_sha256"], q.FULL_DIGEST)

    def test_all_non_success_matrix_results(self):
        for status in ("failure", "cancelled", "timed_out", "skipped", "", None):
            with self.subTest(status=status), self.assertRaises(ValueError):
                self.aggregate(status)

    def test_missing_or_extra_lane(self):
        row = self.rows.pop("first")
        with self.assertRaises(ValueError):
            self.aggregate()
        self.rows["first"] = row
        self.rows["fourth"] = row
        with self.assertRaises(ValueError):
            self.aggregate()

    def test_wrong_scope_or_lane(self):
        for key, value in (("head", "9"*40), ("run", 4321), ("attempt", 2), ("repo_id", 1),
                           ("lane", "second"), ("attempt", True)):
            with self.subTest(key=key, value=value):
                self.rows["first"] = fixture("first")
                self.rows["first"][key] = value
                with self.assertRaises(ValueError):
                    self.aggregate()

    def test_same_runner_rejected(self):
        self.rows["second"]["runner_name"] = self.rows["first"]["runner_name"]
        with self.assertRaises(ValueError):
            self.aggregate()

    def test_wrong_source_compiler_or_cache(self):
        for key, value in (("tree", "4"*40), ("rustc", "4"*40), ("cargo_hack", "4"*64),
                           ("image", ""), ("cache_environment", {})):
            self.rows["first"] = fixture("first")
            self.rows["first"]["state"]["identity"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.aggregate()
        self.rows["first"] = fixture("first")
        for key, value in (("key", "cache-miss"), ("paths", []), ("full_hit", True), ("full_hit", 0)):
            self.rows["first"]["restore"] = fixture("first")["restore"]
            self.rows["first"]["restore"][key] = value
            with self.subTest(restore=key), self.assertRaises(ValueError):
                self.aggregate()

    def test_wrong_coverage(self):
        for lane, field, value in (("first", "count", 290), ("second", "sha256", "5"*64),
                                   ("first", "witnesses", 4), ("second", "witnesses", 1),
                                   ("second", "witnesses", False)):
            self.rows[lane] = fixture(lane)
            self.rows[lane]["result"]["coverage"][field] = value
            with self.subTest(lane=lane, field=field), self.assertRaises(ValueError):
                self.aggregate()
            self.rows[lane] = fixture(lane)

    def test_resources(self):
        for key, value in (("elapsed_ms", 1_200_001), ("samples", 0),
                           ("peak_bytes", 100+q.MAX_TARGET_GROWTH+1), ("peak_bytes", 99)):
            self.rows["first"] = fixture("first")
            self.rows["first"]["result"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.aggregate()

    def test_duplicate_json_keys_and_noncanonical_bytes(self):
        invalid = [b'{"a":1,"a":2}\n', b' {"a":1}\n', b'{}' + b" "*q.MAX_RECEIPT]
        for body in invalid:
            with self.subTest(size=len(body)), self.assertRaises(ValueError):
                q.decode(body)

    def test_exact_download_layout(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for lane, row in self.rows.items():
                directory = root / q.receipt_name(lane, BINDING)
                directory.mkdir()
                (directory / "receipt.json").write_bytes(q.canonical(row))
            self.assertEqual(q.aggregate_directory(root, BINDING, "success"), self.aggregate())
            first = root / q.receipt_name("first", BINDING)
            (first / "extra").touch()
            with self.assertRaises(ValueError):
                q.aggregate_directory(root, BINDING, "success")
            (first / "extra").unlink()
            (first / "receipt.json").unlink()
            (first / "receipt.json").symlink_to(root / q.receipt_name("second", BINDING) / "receipt.json")
            with self.assertRaises(ValueError):
                q.aggregate_directory(root, BINDING, "success")


if __name__ == "__main__":
    unittest.main()
