"""Model-free checks of the frozen admission, identity and stop rules."""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location(
    "trial", Path(__file__).with_name("qualify-rten-ctc-resource.py")
)
trial = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trial)


def rows():
    return [
        {
            "executor": arm, "outputs": list(trial.EXPECTED),
            "errors": [[409, "variant_not_loaded"], [400, "unsupported_v4_option"]],
            **{name: 1_500_000 if arm == "ort" else 1_100_000
               for name in trial.PEAK_METRICS},
            **{name: 10.0 if arm == "ort" else 10.4
               for name in trial.TIME_METRICS},
        }
        for arm in trial.ORDER
    ]


class GateTests(unittest.TestCase):
    def test_known_good(self):
        self.assertEqual(trial.compare(rows())["status"], "GO")

    def test_each_memory_gate_requires_both_absolute_and_relative(self):
        for metric in trial.PEAK_METRICS:
            for baseline, candidate in ((1_000_000, 750_000), (2_000_000, 1_650_000)):
                sample = rows()
                for row in sample:
                    row[metric] = baseline if row["executor"] == "ort" else candidate
                self.assertIn(metric, trial.compare(sample)["failed"])
                self.assertEqual(trial.compare(sample)["status"], "NO_GO")

    def test_each_time_gate_fails(self):
        for metric in trial.TIME_METRICS:
            sample = rows()
            for row in sample:
                row[metric] = 10 if row["executor"] == "ort" else 10.5001
            self.assertEqual(trial.compare(sample)["status"], "NO_GO")

    def test_stability_has_precedence(self):
        for metric in (*trial.PEAK_METRICS, *trial.TIME_METRICS):
            sample = rows()
            sample[3][metric] *= 1.051
            self.assertEqual(trial.compare(sample)["status"], "INCONCLUSIVE_UNSTABLE")

    def test_missing_invalid_and_order_or_output_drift(self):
        for field, value in (("peak_pss_kib", 0), ("steady_rtf", float("nan")),
                             ("executor", "rten"), ("outputs", ["wrong"]), ("errors", [])):
            sample = rows()
            sample[0][field] = value
            with self.assertRaises(ValueError):
                trial.compare(sample)

    def test_identity_validates_times_and_ignores_confidence(self):
        example = {"text": "example", "duration": 1, "words": [
            {"word": "example", "start": 0, "end": 1, "confidence": 0.1}
        ]}
        first = trial.response_identity(example, 16000)
        example["words"][0]["confidence"] = 0.9
        self.assertEqual(trial.response_identity(example, 16000), first)
        example["words"][0]["end"] = 2
        with self.assertRaises(ValueError):
            trial.response_identity(example, 16000)


if __name__ == "__main__":
    unittest.main()
