#!/usr/bin/env python3
"""Model-free admission and measurement identity controls."""
import importlib.util
from pathlib import Path
import re
import statistics
import tempfile
from types import SimpleNamespace
import unittest

path = Path(__file__).with_name("qualify-syom-aac-decoder.py")
spec = importlib.util.spec_from_file_location("qualification", path)
qualification = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qualification)


class QualificationTests(unittest.TestCase):
    def test_shell_tool_pins_match_python(self):
        shell = path.with_name("prepare-syom-aac-decoder.sh").read_text()
        pins = re.findall(
            r'([0-9a-f]+) "\$OUT/tools/(compare-aac-decoders\.py|aac_probe\.rs|ffmpeg)"',
            shell,
        )
        expected = {
            "compare-aac-decoders.py": qualification.RUNNER_SHA,
            "aac_probe.rs": qualification.PROBE_SHA,
            "ffmpeg": qualification.FFMPEG_SHA,
        }
        self.assertEqual(len(pins), len(expected))
        for digest, filename in pins:
            self.assertRegex(digest, r"^[0-9a-f]{64}$", filename)
        self.assertEqual({filename: digest for digest, filename in pins}, expected)

    def test_shell_revision_pins_match_python(self):
        shell = path.with_name("prepare-syom-aac-decoder.sh").read_text()
        pins = re.findall(r"^(BASE|CANDIDATE)=([^\n]+)$", shell, re.MULTILINE)
        self.assertEqual(len(pins), 2)
        for name, digest in pins:
            self.assertRegex(digest, r"^[0-9a-f]{40}$", name)
        self.assertEqual(
            dict(pins),
            {
                "BASE": qualification.REVISIONS["baseline"],
                "CANDIDATE": qualification.REVISIONS["candidate"],
            },
        )

    def test_cpu_ranges(self):
        self.assertEqual(qualification.parse_cpu_set("0-2,4,7-8\n"), {0, 1, 2, 4, 7, 8})
        for bad in ("", "2-1", "1-2-3", "x"):
            with self.assertRaises(ValueError):
                qualification.parse_cpu_set(bad)

    def test_busy_fraction(self):
        self.assertEqual(qualification.busy_fraction({1: (100, 90)}, {1: (200, 189)}), {1: 0.01})
        self.assertEqual(qualification.busy_fraction({1: (100, 90)}, {1: (200, 180)}), {1: 0.10})
        for after in ({2: (200, 190)}, {1: (100, 90)}, {1: (200, 201)}):
            with self.assertRaises(ValueError):
                qualification.busy_fraction({1: (100, 90)}, after)

    def test_report_binds_binaries_fixtures_affinity_and_recomputed_gate(self):
        hashes = {"base": "a", "candidate": "b"}
        for passed in (True, False):
            summary = {"one": {"latency_pass": passed}}
            module = SimpleNamespace(compare=lambda _: summary)
            report = {"cpu_affinity": [1], "binary_sha256": hashes,
                      "fixture_sha256": qualification.FIXTURES, "results": {}, "summary": summary}
            self.assertEqual(qualification.verify_report(module, report, hashes), passed)
            for key, invalid in (("cpu_affinity", [0]), ("binary_sha256", {}), ("fixture_sha256", {}),
                                 ("summary", {"one": {"latency_pass": not passed}})):
                with self.assertRaises(ValueError):
                    qualification.verify_report(module, dict(report, **{key: invalid}), hashes)

    def test_sanitization_retains_recomputable_ratios_without_pcm_or_raw_times(self):
        hashes = {"base": "a", "candidate": "b"}
        names = ("one:file",)
        pairs = {"base": [{"seconds": [1.0] * 7, "planes": ["private"]}] * 7,
                 "candidate": [{"seconds": [float(i)] * 7, "planes": ["private"]} for i in range(1, 8)]}
        summary = {names[0]: {"median_paired_time_ratio": 4.0, "median_peak_rss_kib": {"base": 1, "candidate": 2},
                              "latency_pass": False}}
        module = SimpleNamespace(compare=lambda _: summary)
        report = {"cpu_affinity": [1], "binary_sha256": hashes, "fixture_sha256": qualification.FIXTURES,
                  "results": {names[0]: pairs}, "summary": summary, "platform": "Linux"}
        public = qualification.sanitize_report(module, report, hashes, "raw-hash")
        self.assertNotIn("results", public)
        self.assertNotIn("seconds", repr(public))
        self.assertNotIn("planes", repr(public))
        self.assertEqual(statistics.median(public["cases"][names[0]]["paired_median_ratios"]), 4.0)
        self.assertFalse(public["pass"])
        self.assertEqual(public["raw_report_sha256"], "raw-hash")

    def test_evidence_is_write_once(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "evidence").mkdir()
            qualification.record(root, "summary.json", {"pass": False})
            with self.assertRaises(FileExistsError):
                qualification.record(root, "summary.json", {"pass": True})


if __name__ == "__main__":
    unittest.main()
