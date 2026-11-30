#!/usr/bin/env python3
"""Model-free guards for the explicit supplemental container run."""
import importlib.util
import json
import sys
from pathlib import Path
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("consumer", ROOT / "scripts/check-v4-container-consumer.py")
CONSUMER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CONSUMER)


class ContainerGuards(unittest.TestCase):
    def shell(self, function, *args):
        result = subprocess.run(
            ["bash", "-c", 'source scripts/check-v4-container-supplemental.sh; "$@"',
             "sh", function, *args], cwd=ROOT, capture_output=True, text=True,
        )
        return result.returncode

    def test_catalogue_plan_identity(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        from package_v4_profiles import catalogue_plan
        manifest = json.loads((ROOT / "models/v4-release-manifest.json").read_bytes())
        for prefix in ("gigaam-v4-ctc", "gigaam-multilingual-v2"):
            bundles = [entry for entry in manifest["bundles"] if entry["id"].startswith(prefix)]
            self.assertEqual(len(bundles), 1 if prefix.endswith("ctc") else 2)
            for entry in bundles:
                plan = catalogue_plan(entry["id"])
                self.assertEqual(plan.trusted_plan_sha256, entry["trusted_plan_sha256"])
                self.assertEqual([volume.name for volume in plan.volumes],
                                 [volume["name"] for volume in entry["volumes"]])

    def test_memory_thresholds(self):
        for profile, required in [("ctc", 7), ("mlv2", 14)]:
            with self.subTest(profile=profile):
                threshold = required * 1024**2
                self.assertEqual(self.shell("require_memory", str(15 * 1024**2), str(threshold), str(required)), 0)
                self.assertNotEqual(self.shell("require_memory", str(15 * 1024**2), str(threshold - 1), str(required)), 0)
                self.assertNotEqual(self.shell("require_memory", str(15 * 1024**2 - 1), str(threshold), str(required)), 0)
                self.assertNotEqual(self.shell("require_memory", "", "invalid", str(required)), 0)

    def test_ctc_wrong_family_rejection(self):
        # Exact typed loader failure from the first hosted negative control.
        diagnostic = """Error: invalid Multilingual-v2 streaming manifest

Caused by:
    TOML parse error at line 36, column 12
       |
    36 | [artifacts.e2e_ctc]
       |            ^^^^^^^
    unknown variant `e2e_ctc`, expected one of `frontend`, `step`, `raw_decoder`, `raw_joint`, `raw_tokenizer`, `e2e_decoder`, `e2e_joint`, `e2e_tokenizer`, `official_state_manifest`, `official_manifest_alias`, `official_saved_config`
"""
        self.assertEqual(self.shell("require_ctc_wrong_family_rejection", "1", diagnostic), 0)
        for rc, output in [("0", diagnostic), ("124", diagnostic), ("125", diagnostic),
                           ("1", "Error: model load error"),
                           ("1", "Error: invalid Multilingual-v2 streaming manifest"),
                           ("1", diagnostic.replace("[artifacts.e2e_ctc]", "[artifacts.unknown]")),
                           ("1", diagnostic.replace("unknown variant `e2e_ctc`", "unknown variant `unknown`")),
                           ("1", diagnostic.replace("Multilingual-v2", "v4 CTC"))]:
            with self.subTest(rc=rc, output=output):
                self.assertNotEqual(self.shell("require_ctc_wrong_family_rejection", rc, output), 0)

    def test_multilingual_negative_diagnostics(self):
        path = "/models/file"
        missing = """Error: Multilingual-v2 native streaming pack root is unavailable

Caused by:
    No such file or directory (os error 2)
"""
        wrong_native = """Error: invalid Multilingual-v2 streaming manifest

Caused by:
    TOML parse error at line 39, column 12
       |
    39 | [artifacts.encoder]
       |            ^^^^^^^
    unknown variant `encoder`, expected one of `frontend`, `step`, `raw_decoder`, `raw_joint`, `raw_tokenizer`, `e2e_decoder`, `e2e_joint`, `e2e_tokenizer`, `official_state_manifest`, `official_manifest_alias`, `official_saved_config`
"""
        wrong_family = f"""Error: model load error at {path}

Caused by:
    0: invalid versioned model pack manifest
    1: TOML parse error at line 9, column 7
         |
       9 | abi = "multilingual_v2_rnnt_split_v1"
         |       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
       unknown variant `multilingual_v2_rnnt_split_v1`, expected `v4_rnnt_split_v1`
"""
        for label, diagnostic in [("ml-missing-pack", missing),
                                  ("ml-mismatched-native", wrong_native),
                                  ("ml-mismatched-family", wrong_family)]:
            with self.subTest(label=label):
                self.assertEqual(self.shell("require_multilingual_rejection", label, "1", path, diagnostic), 0)
                for rc in ("0", "124", "125"):
                    self.assertNotEqual(self.shell("require_multilingual_rejection", label, rc, path, diagnostic), 0)
                self.assertNotEqual(self.shell("require_multilingual_rejection", label, "1", path, "Error: No such file or directory (os error 2)"), 0)
        for label, diagnostic in [("ml-missing-pack", missing.replace("os error 2", "os error 13")),
                                  ("ml-missing-pack", missing.replace("native streaming", "file")),
                                  ("ml-mismatched-native", wrong_native.replace("[artifacts.encoder]", "[artifacts.step]")),
                                  ("ml-mismatched-native", wrong_native.replace("unknown variant `encoder`", "unknown variant `step`")),
                                  ("ml-mismatched-family", wrong_family.replace(path, "/other/path")),
                                  ("ml-mismatched-family", wrong_family.replace("invalid versioned model pack manifest", "invalid other manifest")),
                                  ("ml-mismatched-family", wrong_family.replace('abi = "multilingual_v2_rnnt_split_v1"', 'abi = "other"')),
                                  ("ml-mismatched-family", wrong_family.replace("expected `v4_rnnt_split_v1`", "expected `other`"))]:
            with self.subTest(label=label, diagnostic=diagnostic):
                self.assertNotEqual(self.shell("require_multilingual_rejection", label, "1", path, diagnostic), 0)

    def test_memory_events_fail_closed(self):
        good = "low 0\nhigh 0\nmax 0\noom 0\noom_kill 0"
        self.assertEqual(self.shell("require_memory_events", "1", "2", good), 0)
        for peak, events in [("0", good), ("3", good), ("max", good), ("1", ""),
                             ("1", good.replace("oom 0", "oom 1")),
                             ("1", good.replace("oom_kill 0", "oom_kill 1")),
                             ("1", good + "\noom_kill 1")]:
            with self.subTest(peak=peak, events=events):
                self.assertNotEqual(self.shell("require_memory_events", peak, "2", events), 0)

    def test_ready_contracts(self):
        for profile in ("rnnt", "ctc", "mlv2"):
            version, family, head, http_query, ws_query = CONSUMER.profile_contract(profile)
            ready = {
                "type": "ready", "version": version, "sample_rate": 16000, "supported_rates": [16000],
                "native_v4": {
                    "model_family": family, "model_head": head, "model_precision": "fp32",
                    "transcript_style": "raw", "future_context_ms": 320, "endpoint_mode": "manual",
                },
            }
            if profile == "mlv2":
                self.assertEqual(http_query, "?language_hint=ru")
                self.assertIn("model_family=gigaam_multilingual_v2", ws_query)
                ready["native_v4"]["language_conditioning"] = {
                    "vector": [0., 1.] + [0.] * 30,
                    "alias_kz": "kk", "detected_language": False,
                }
            elif profile == "ctc":
                self.assertEqual(http_query, "")
                self.assertIn("model_head=ctc", ws_query)
            else:
                self.assertEqual((http_query, ws_query), ("", ""))
            self.assertIs(CONSUMER.check_ready(ready, profile), ready["native_v4"])
            if profile == "mlv2":
                ready["native_v4"]["language_conditioning"]["vector"][1] = 0.
                with self.assertRaises(ValueError):
                    CONSUMER.check_ready(ready, profile)
            ready["version"] = "1.0"
            with self.assertRaises(ValueError):
                CONSUMER.check_ready(ready, profile)


if __name__ == "__main__":
    unittest.main()
