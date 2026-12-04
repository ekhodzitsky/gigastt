"""Model-free paired-scheduler and artifact parser checks."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from build_and_run import cargo_product, check_budget
from measure import BLOCKS, decide, measure


class MeasurementTests(unittest.TestCase):
    @patch("measure.sample", side_effect=lambda _, calls: (1000 * calls, 900 * calls))
    def test_actual_call_counts_and_balanced_positions(self, _sample):
        rows = []
        emit = lambda kind, **data: rows.append((kind, data))
        self.assertTrue(measure("added-work", ("a", "a", 4, 5), {"a": object()}, False, emit))
        self.assertEqual(len(rows), BLOCKS * 4 + 1)
        self.assertEqual([row["arm"] for _, row in rows[:8]], [0, 1, 1, 0, 1, 0, 0, 1])
        self.assertEqual(rows[-1][1]["intervals"], {"wall": (1.25,) * 3, "cpu": (1.25,) * 3})
        self.assertTrue(all(row["calls"] == 4 + row["arm"] for _, row in rows[:-1]))

    def test_unstable_null_and_positive_rejections(self):
        self.assertFalse(decide({"wall": (0.94, 1, 1.02), "cpu": (0.98, 1, 1.02)}, "base-pointer"))
        self.assertFalse(decide({"wall": (1.10, 1.15, 1.25), "cpu": (1.05, 1.11, 1.24)}, "added-work"))
        self.assertEqual(decide({"wall": (1.07, 1.10, 1.15), "cpu": (1.0, 1.03, 1.08)}, "treatment"),
                         "MIXED_OR_WIDE_INTERVAL")


class ScratchBudgetTests(unittest.TestCase):
    @patch("build_and_run.shutil.disk_usage")
    def test_missing_entry_during_build_does_not_invalidate_budget(self, disk):
        disk.return_value.free = 8 * 1024**3
        with tempfile.TemporaryDirectory() as tmp:
            scratch = Path(tmp)
            payload = scratch / "payload"
            payload.write_bytes(b"abc")
            with patch("build_and_run.os.walk", return_value=[(tmp, [], ["vanished", "payload"])]):
                self.assertEqual(check_budget(scratch), scratch.lstat().st_size + payload.stat().st_size)
            disk.return_value.free = 2 * 1024**3
            with self.assertRaisesRegex(RuntimeError, "less than 4 GiB"):
                check_budget(scratch)


class CargoArtifactTests(unittest.TestCase):
    def test_witness_requires_correct_source_and_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target"
            target.mkdir()
            product = target / "libg711_pair.so"
            product.touch()
            event = {"reason": "compiler-artifact", "fresh": False,
                     "target": {"name": "g711_pair", "kind": ["example"], "crate_types": ["cdylib"],
                                "src_path": str(root / "crates/gigastt-core/examples/g711_pair.rs")},
                     "profile": {"test": False, "opt_level": "3"}, "filenames": [str(product)]}
            log = root / "log"
            log.write_text(json.dumps(event) + "\n")
            self.assertEqual(cargo_product(log, target, root), product)
            event["fresh"] = True
            log.write_text(json.dumps(event) + "\n")
            with self.assertRaisesRegex(RuntimeError, "profile or cache"):
                cargo_product(log, target, root)
            event["fresh"] = False
            log.write_text(json.dumps(event) + "\n")
            with self.assertRaisesRegex(RuntimeError, "number or origin"):
                cargo_product(log, root / "other-target", root)


if __name__ == "__main__":
    unittest.main()
