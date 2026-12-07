"""Model-free wrapper admission, ordering and fail-closed export tests."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import balanced_qualification as q


def success_summary():
    return {
        "qualified": False,
        "controls_pass": True,
        "candidate_measurement_pass": True,
        "candidate_load_gates": dict.fromkeys(q.NONFAULT_GATES, True),
        "cohorts": {k: {"protocol_pass": True}
                    for k in ("same_binary", "known_http_delay", "candidate")},
    }


class WrapperTests(unittest.TestCase):
    def test_complete_measurement_only(self):
        result = success_summary()
        self.assertTrue(q.measurement_pass(result))
        for key in q.NONFAULT_GATES:
            bad = success_summary()
            bad["candidate_load_gates"][key] = False
            self.assertFalse(q.measurement_pass(bad))
        bad = success_summary()
        bad["candidate_load_gates"]["watchdog-candidate"] = True
        self.assertFalse(q.measurement_pass(bad))
        bad = success_summary()
        bad["qualified"] = True
        self.assertFalse(q.measurement_pass(bad))

    def test_invalid_attempt_rejects_before_creating_output(self):
        with tempfile.TemporaryDirectory() as folder:
            args = SimpleNamespace(mode="hosted", out=Path(folder)/"raw")
            with patch.dict(os.environ, {"GITHUB_ACTIONS": "true", "GITHUB_RUN_ATTEMPT": "2"}):
                with self.assertRaises(RuntimeError):
                    q.run(args)
            self.assertFalse(args.out.exists())

    def test_canary_admission_and_order(self):
        for fail_canary in (True, False):
            with self.subTest(fail_canary=fail_canary), tempfile.TemporaryDirectory() as folder:
                path = Path(folder)/"raw"
                args = SimpleNamespace(mode="hosted", out=path)
                order = []
                identity, cases, expected = {"identity": 1}, [{"id": "example"}], {"reference": 1}

                def binding(a):
                    order.append("binding")
                    return identity, cases, Path("unused-long-fixture")

                def geometry(*_):
                    order.append("geometry")
                    return "oracles"

                def affinity(*_):
                    order.append("affinity")
                    return [0, 1, 2, 3], [0, 1, 2, 3]

                def reference(*_):
                    order.append("reference")
                    return "reference"

                def preflight(*_):
                    order.append("preflight")

                def canary(*_):
                    order.append("canary")
                    (path/"canary").mkdir()
                    gates = dict.fromkeys(("quality", "negative", "health_after",
                                           "clean_shutdown", "p95", "p99", "peak_rss"), True)
                    gates["p99"] = not fail_canary
                    result = {"gates": gates, "expected": expected}
                    q.write_json(path/"canary/result.json", result)
                    return result

                def measure(a, actual_cases, ref, out, cpus, observe):
                    order.append("measure")
                    self.assertEqual(actual_cases, cases)
                    self.assertEqual(ref, expected)
                    self.assertEqual(cpus, [0, 1, 2, 3])
                    out.mkdir()
                    value = success_summary()
                    q.write_json(out/"measurement-summary.json", value)
                    return value

                with patch.dict(os.environ, {"GITHUB_ACTIONS": "true", "GITHUB_RUN_ATTEMPT": "1"}), \
                        patch.object(q, "verify_binding", binding), \
                        patch.object(q, "make_oracles", geometry), \
                        patch.object(q, "hosted_affinity", affinity), \
                        patch.object(q, "reference_asr", reference), \
                        patch.object(q, "preflight", preflight), \
                        patch.object(q, "canary", canary), \
                        patch.object(q, "run_measurement", measure):
                    self.assertEqual(q.run(args), int(fail_canary))
                prefix = ["binding", "geometry", "affinity", "reference", "preflight", "canary"]
                self.assertEqual(order, prefix if fail_canary else prefix + ["binding", "measure", "binding"])
                report = q.read(path/"balanced-result.json")
                self.assertIs(report["qualified"], False)
                self.assertEqual(report["measurement_pass"], not fail_canary)

    def test_export_only_sanitized_aggregate_on_failure_and_success(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw = root/"raw"
            measurement = raw/"measurement"
            measurement.mkdir(parents=True)
            (root/"evidence").mkdir()
            (measurement/"private-observations.json").write_text('{"transcript":"DO NOT PUBLISH"}')
            q.write_json(raw/"balanced-result.json", {
                "measurement_pass": True, "correctness": True,
                "failure": "PRIVATE PATH", "stage": "complete-measurement-only",
            })
            q.write_json(measurement/"measurement-summary.json", success_summary())
            self.assertEqual(q.export(root, 1), 1)
            self.assertIs(q.read(root/"evidence/balanced-qualification.json")["measurement_pass"], False)
            self.assertEqual(q.export(root, 0), 0)
            exported = q.read(root/"evidence/balanced-qualification.json")
            self.assertTrue(exported["measurement_pass"])
            self.assertFalse(exported["qualified"])
            self.assertEqual(set(p.name for p in (root/"evidence").iterdir()),
                             {"measurement-summary.json", "balanced-qualification.json"})
            for path in (root/"evidence").iterdir():
                self.assertNotIn("PRIVATE PATH", path.read_text())
                self.assertNotIn("DO NOT PUBLISH", path.read_text())


if __name__ == "__main__":
    unittest.main()
