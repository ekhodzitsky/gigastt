#!/usr/bin/env python3
"""Model-free guards for the explicit CTC container run."""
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
            ["bash", "-c", 'source scripts/check-v4-container-ctc.sh; "$@"',
             "sh", function, *args], cwd=ROOT, capture_output=True, text=True,
        )
        return result.returncode

    def test_catalogue_plan_identity(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        from package_v4_profiles import catalogue_plan
        manifest = json.loads((ROOT / "models/v4-release-manifest.json").read_bytes())
        entries = [entry for entry in manifest["bundles"] if entry["id"] == "gigaam-v4-ctc-fp32-cpu-v1"]
        self.assertEqual(len(entries), 1)
        entry, = entries
        plan = catalogue_plan(entry["id"])
        self.assertEqual(plan.trusted_plan_sha256, entry["trusted_plan_sha256"])
        self.assertEqual(len(plan.volumes), 2)
        self.assertEqual([volume.name for volume in plan.volumes], [volume["name"] for volume in entry["volumes"]])

    def test_memory_threshold(self):
        total = 15 * 1024**2
        required = 7 * 1024**2
        self.assertEqual(self.shell("require_memory", str(total), str(required)), 0)
        self.assertNotEqual(self.shell("require_memory", str(total), str(required - 1)), 0)
        self.assertNotEqual(self.shell("require_memory", str(total - 1), str(required)), 0)
        self.assertNotEqual(self.shell("require_memory", "", "invalid"), 0)
        self.assertNotEqual(self.shell("require_memory", str(total), str(total + 1)), 0)

    def test_invalid_mode_exits_before_docker(self):
        for arguments in (["supplemental"], ["--ctc-only", "--ctc-only"]):
            result = subprocess.run(["bash", "scripts/check-v4-container.sh", *arguments], cwd=ROOT,
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)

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
        self.assertEqual(self.shell("require_ctc_rejection", "ctc-as-multilingual", "1", diagnostic), 0)
        for rc, output in [("0", diagnostic), ("124", diagnostic), ("125", diagnostic),
                           ("1", "Error: model load error"),
                           ("1", "Error: invalid Multilingual-v2 streaming manifest"),
                           ("1", diagnostic.replace("[artifacts.e2e_ctc]", "[artifacts.unknown]")),
                           ("1", diagnostic.replace("unknown variant `e2e_ctc`", "unknown variant `unknown`")),
                           ("1", diagnostic.replace("Multilingual-v2", "v4 CTC"))]:
            with self.subTest(rc=rc, output=output):
                self.assertNotEqual(self.shell("require_ctc_rejection", "ctc-as-multilingual", rc, output), 0)

    def test_ctc_pack_negative_diagnostics(self):
        missing = """Error: model load error at /models/file

Caused by:
    0: missing versioned model pack manifest
    1: No such file or directory (os error 2)
"""
        mismatch = """Error: model load error at /models/file

Caused by:
    0: invalid v4 CTC streaming manifest
    1: TOML parse error at line 32, column 12
       32 | [artifacts.config]
       unknown variant `config`, expected one of `frontend`, `step`, `raw_ctc`, `e2e_ctc`
"""
        for label, diagnostic in [("missing-pack", missing), ("mismatched-native", mismatch)]:
            self.assertEqual(self.shell("require_ctc_rejection", label, "1", diagnostic), 0)
            for rc in ("0", "124", "125"):
                self.assertNotEqual(self.shell("require_ctc_rejection", label, rc, diagnostic), 0)
            self.assertNotEqual(self.shell("require_ctc_rejection", label, "1", "Error: model load error at /models/file"), 0)
            self.assertNotEqual(self.shell("require_ctc_rejection", label, "1", diagnostic.replace("/models/file", "/other")), 0)
        self.assertNotEqual(self.shell("require_ctc_rejection", "missing-pack", "1", missing.replace("os error 2", "os error 13")), 0)
        self.assertNotEqual(self.shell("require_ctc_rejection", "mismatched-native", "1", mismatch.replace("[artifacts.config]", "[artifacts.other]")), 0)
        self.assertNotEqual(self.shell("require_ctc_rejection", "mismatched-native", "1", mismatch.replace("unknown variant", "other diagnostic")), 0)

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
        for profile in ("rnnt", "ctc"):
            head, ws_query = CONSUMER.profile_contract(profile)
            ready = {
                "type": "ready", "version": "1.4", "sample_rate": 16000, "supported_rates": [16000],
                "native_v4": {
                    "model_family": "gigaam_v4", "model_head": head, "model_precision": "fp32",
                    "transcript_style": "raw", "future_context_ms": 320, "endpoint_mode": "manual",
                },
            }
            self.assertEqual(ws_query, "&model_family=gigaam_v4&model_head=ctc" if profile == "ctc" else "")
            self.assertIs(CONSUMER.check_ready(ready, profile), ready["native_v4"])
            ready["native_v4"]["model_head"] = "rnnt" if profile == "ctc" else "ctc"
            with self.assertRaises(ValueError):
                CONSUMER.check_ready(ready, profile)
        with self.assertRaises(ValueError):
            CONSUMER.profile_contract("mlv2")


if __name__ == "__main__":
    unittest.main()
