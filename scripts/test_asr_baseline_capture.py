"""Model-free validation of the optional, exact ASR binary capture."""
import copy
import json
import os
import platform
import subprocess
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import capture_asr_baseline as capture


def elf(extra=b""):
    data = bytearray(64)
    data[:7] = b"\x7fELF\x02\x01\x01"
    struct.pack_into("<HHI", data, 16, 3, 62, 1)
    return bytes(data) + extra


BASE = "a" * 40
HEAD = "b" * 40
TREE = "c" * 40
BASE_TREE = "d" * 40


def valid_report():
    asr = capture.ASR
    sample = {
        "cpu_affinity": "0-1", "load_seconds": 1.0, "first_seconds": 0.4,
        "rss_kib": 400000, "peak_rss_kib": 500000, "first_text": "fixture",
        "provider": "cpu", "pool_size": 1, "threads": 2,
        "cases": {name: {"seconds": 0.2, "iterations": asr.ASSETS["workload"][name]["iterations"],
                         "duration": asr.ASSETS["workload"][name]["duration"], "text": "fixture"}
                  for name in asr.CASES},
    }
    return {
        "cpu_affinity": [0, 1], "inputs_verified": True, "protocol": 2,
        "assets": copy.deepcopy(asr.ASSETS),
        "audio_sha256": {name: entry["sha256"] for name, entry in asr.ASSETS["workload"].items()},
        "reviewed_text_sha256": capture.identity.file_digest(asr.REVIEW_FILE),
        "revisions": {"base": BASE, "candidate": HEAD},
        "binary_sha256": {"base": "1" * 64, "candidate": capture.digest(elf())},
        "heads": {name: {side: [copy.deepcopy(sample) for _ in range(asr.ROUNDS)]
                         for side in ("base", "candidate")} for name in asr.HEADS},
    }


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.enterContext(patch.object(capture, "ROOT", self.root))
        self.enterContext(patch.object(capture, "git", side_effect=self.git))
        self.enterContext(patch.object(capture.identity, "native_ort", return_value=capture.identity.ORT_STATIC))
        # The original comparator's worktree has already been removed.
        self.source = Path(tempfile.gettempdir()) / f"gigastt-asr-revisions-{self.root.name}" / "candidate"
        self.target, command = capture.ASR.build_role_args(self.source, self.root / "target", "candidate", HEAD)
        self.target.mkdir(parents=True)
        self.binary = self.target / "asr_revision_probe-fixture"
        self.binary.write_bytes(elf())
        package = self.root / "crates/gigastt-core"
        package.mkdir(parents=True)
        (package / "Cargo.toml").write_text('[package]\nversion="2.24.0"\n[features]\ndefault=["a"]\na=[]\n')
        (self.root / "Cargo.lock").write_text("fixture lock")
        (self.root / "scripts").mkdir()
        harness = self.root / "scripts/asr-revision-probe.rs"
        harness.write_bytes(b"fixture probe")
        self.report_dir = self.root / "target/asr-revisions"
        self.report_dir.mkdir()
        self.log = self.report_dir / "candidate-build.jsonl"
        self.artifact = {
            "reason": "compiler-artifact", "executable": str(self.binary), "fresh": False,
            "package_id": f"path+{(self.source / 'crates/gigastt-core').as_uri()}#2.24.0",
            "features": ["default", "a"],
            "profile": {"opt_level": "3", "debuginfo": 0, "debug_assertions": False,
                        "overflow_checks": False, "test": True},
            "target": {"name": "asr_revision_probe", "kind": ["test"], "crate_types": ["bin"],
                       "test": True, "src_path": str(self.source / capture.ASR.PROBE)},
        }
        self.report = valid_report()
        self.report["harness_sha256"] = capture.identity.file_digest(harness)
        self.report["build_receipts"] = {"candidate": {
            "revision": HEAD, "tree": TREE, "target": "asr_revision_probe", "command": command,
            "binary_sha256": capture.digest(elf()),
        }}
        self.write_log()
        self.physical_path = self.root / "target/performance-identity/asr.json"
        self.physical_path.parent.mkdir()
        self.physical = {
            "schema": 1, "role": "asr", "head": HEAD, "tree": TREE, "base": BASE,
            "base_tree": BASE_TREE, "run": 123, "attempt": 1,
            "software": {
                "image": ["ubuntu", "fixture"], "tools": [["6" * 64, "7" * 64]] * 7, "packages": "2" * 64,
                "models": {f"{head}/{name}": sha for head, files in capture.ASR.ASSETS["models"].items()
                           for name, sha in files.items()},
                "native_ort": capture.identity.ORT_STATIC, "cache_action": "3" * 64,
                "env": "4" * 64, "cpu": "5" * 64, "affinity": 4, "quota": ["max 100000"],
            },
        }
        self.write_physical()

    def git(self, *args):
        return {("rev-parse", "HEAD"): HEAD, ("status", "--porcelain", "--untracked-files=normal"): "",
                ("merge-base", "--is-ancestor", BASE, HEAD): "", ("rev-parse", HEAD + "^{tree}"): TREE,
                ("rev-parse", BASE + "^{tree}"): BASE_TREE}[args]

    def write_report(self):
        (self.report_dir / "report.json").write_text(json.dumps(self.report))

    def write_log(self):
        self.log.write_text(json.dumps(self.artifact) + "\n" + '{"reason":"build-finished","success":true}\n')
        self.report["build_receipts"]["candidate"]["build_jsonl_sha256"] = capture.identity.file_digest(self.log)
        self.write_report()

    def write_physical(self):
        self.physical_path.write_text(json.dumps(self.physical))

    def evidence(self):
        return capture.candidate_evidence(BASE, HEAD, 123, 1)

    def test_exact_candidate_reconstruction_and_sanitized_attestation(self):
        data, record, source = self.evidence()
        self.assertEqual(data, elf())
        self.assertEqual(source, self.source)
        self.assertEqual(self.target, self.root / "target/asr-builds/candidate" / HEAD)
        self.assertEqual(record["head"], HEAD)
        self.assertEqual(record["tree"], TREE)
        self.assertEqual(record["elf_sha256"], capture.digest(elf()))
        self.assertEqual(record["report_sha256"], capture.identity.file_digest(self.report_dir / "report.json"))
        encoded = json.dumps(record)
        for private in (str(self.root), str(source), "fixture probe", "first_text", "model", "command"):
            self.assertNotIn(private, encoded)

    def test_missing_wrong_or_changed_build_and_gate_evidence(self):
        self.artifact["fresh"] = True
        self.write_log()
        with self.assertRaises(ValueError):
            self.evidence()
        self.artifact["fresh"] = False
        self.write_log()
        self.binary.write_bytes(elf(b"changed"))
        with self.assertRaises(capture.Unavailable):
            self.evidence()
        self.binary.write_bytes(elf())
        self.log.write_text("stale")
        with self.assertRaises(capture.Unavailable):
            self.evidence()
        self.write_log()
        self.report["heads"]["rnnt"]["candidate"][0]["cases"]["long.wav"]["text"] = "wrong"
        self.write_report()
        with self.assertRaises(ValueError):
            self.evidence()

    def test_wrong_source_role_and_physical_attempt(self):
        self.report["build_receipts"]["candidate"]["revision"] = BASE
        self.write_report()
        with self.assertRaises(capture.Unavailable):
            self.evidence()
        self.report["build_receipts"]["candidate"]["revision"] = HEAD
        self.write_report()
        for key, wrong in (("run", 124), ("attempt", 2), ("role", "speaker"), ("head", BASE)):
            with self.subTest(key=key):
                saved = self.physical[key]
                self.physical[key] = wrong
                self.write_physical()
                with self.assertRaises(capture.Unavailable):
                    self.evidence()
                self.physical[key] = saved
        self.write_physical()
        self.physical["software"]["native_ort"] = "0" * 64
        self.write_physical()
        with self.assertRaises(capture.Unavailable):
            self.evidence()

    def test_symlink_and_missing_current_receipt(self):
        real = self.binary.with_name("actual")
        self.binary.rename(real)
        self.binary.symlink_to(real.name)
        with self.assertRaises(capture.Unavailable):
            self.evidence()
        self.binary.unlink()
        real.rename(self.binary)
        self.physical_path.unlink()
        with self.assertRaises(OSError):
            self.evidence()


class NativeAndPrivacyTests(unittest.TestCase):
    def test_only_reviewed_host_paths_and_no_credential_patterns(self):
        source = Path("/tmp/gigastt-asr-revisions-reviewed/candidate")
        capture.review_elf_bytes(elf(b"/home/runner/.cargo/registry/src/crate/file.rs\x00"
                                     b"/tmp/gigastt-asr-revisions-reviewed/candidate/src.rs"), source)
        fake_token = b"ghp_" + b"X" * 36
        for data in (b"not ELF", elf(b"/home/unknown/private.rs"), elf(b"/root/private"),
                     elf(b"/tmp/unreviewed/private"), elf(b"/home/runner/.ssh/private"),
                     elf(fake_token), elf(b"-----BEGIN PRIVATE KEY-----\n" + b"A" * 40)):
            with self.subTest(size=len(data)), self.assertRaises(capture.Unavailable):
                capture.review_elf_bytes(data, source)

    def test_dynamic_needed_and_loader_resolution_strict(self):
        valid = " 0x0001 (NEEDED) Shared library: [libc.so.6]\n"
        self.assertEqual(capture.needed(valid), ["libc.so.6"])
        for output in (valid * 2, valid + "(RUNPATH)", valid.replace("libc.so.6", "libonnxruntime.so"),
                       valid.replace("libc.so.6", "/tmp/libc.so.6")):
            with self.assertRaises(capture.Unavailable):
                capture.needed(output)
        loader = ("linux-vdso.so.1 (0x123)\nlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x456)\n"
                  "/lib64/ld-linux-x86-64.so.2 (0x789)\n")
        self.assertEqual(capture.loader_paths(loader), {"libc.so.6": Path("/lib/x86_64-linux-gnu/libc.so.6")})
        for output in (loader.replace(" (0x456)", " not found"), loader + loader,
                       loader.replace("/lib64/ld-linux-x86-64.so.2 (0x789)", "unknown")):
            with self.assertRaises(capture.Unavailable):
                capture.loader_paths(output)

    def test_reviewed_loader_main_mapping_is_first_unique_and_nonzero(self):
        # Exact observed trace-program syntax, with synthetic address values.
        main = "\t (0x0000000000001000)\n"
        closure = ("\tlinux-vdso.so.1 (0x0000000000002000)\n"
                   "\tlibc.so.6 => /usr/lib/x86_64-linux-gnu/libc.so.6 (0x0000000000003000)\n"
                   "\t/lib64/ld-linux-x86-64.so.2 (0x0000000000004000)\n")
        known = capture.MAIN_TRACE_LOADER_SHA256
        expected = capture.loader_paths(closure)
        self.assertEqual(capture.loader_paths(main + closure, loader_sha256=known), expected)
        self.assertEqual(capture.loader_paths(closure, loader_sha256=known), expected)
        for output in (main + main + closure, closure + main, main.replace("1000", "2000") + closure,
                       main.replace("1000", "0000") + closure, main.replace("0000000000001000", "1000") + closure,
                       main.replace("\t ", " ") + closure, main + closure + "unknown (0x5000)\n",
                       main + closure.replace(" => /usr/lib/x86_64-linux-gnu/libc.so.6", " => not found")):
            with self.subTest(output=output), self.assertRaises(capture.Unavailable):
                capture.loader_paths(output, loader_sha256=known)
        for identity in (None, "0" * 64):
            with self.assertRaises(capture.Unavailable):
                capture.loader_paths(main + closure, loader_sha256=identity)

    @unittest.skipUnless(platform.system() == 'Linux' and platform.machine() == 'x86_64'
                         and Path(capture.LOADER).exists(), 'Linux x86-64 glibc capture only')
    def test_actual_glibc_trace_program_syntax(self):
        # LD_TRACE_LOADED_OBJECTS=2 is an explicit test control: glibc prints
        # main_map as well as the named dependencies. The production inspector
        # still does not pass the variable or accept an unknown loader identity.
        with tempfile.TemporaryDirectory() as tmp:
            copied = Path(tmp) / "candidate.elf"
            copied.write_bytes(Path("/usr/bin/true").read_bytes())
            copied.chmod(0o600)
            output = subprocess.check_output([capture.LOADER, "--list", str(copied)],
                env={"PATH": "/usr/bin:/bin", "LANG": "C", "LC_ALL": "C", "LD_TRACE_LOADED_OBJECTS": "2"},
                text=True, timeout=10)
            self.assertRegex(output.splitlines()[0], r"^\t \(0x[0-9a-f]{16}\)$")
            actual_identity = capture.system_digest(capture.trusted_system_file(Path(capture.LOADER)))
            normal = capture.loader_paths(capture.native_command(capture.LOADER, "--list", str(copied)),
                                          loader_sha256=actual_identity)
            if actual_identity != capture.MAIN_TRACE_LOADER_SHA256:
                with self.assertRaises(capture.Unavailable):
                    capture.loader_paths(output, loader_sha256=actual_identity)
            # The known identity here is a parser-level fixture, not a claim
            # that the local loader is the authenticated hosted binary.
            forced = capture.loader_paths(output, loader_sha256=capture.MAIN_TRACE_LOADER_SHA256)
            self.assertEqual(forced, normal)

    @unittest.skipUnless(platform.system() == 'Linux' and platform.machine() == 'x86_64'
                         and Path(capture.LOADER).exists(), 'Linux x86-64 glibc capture only')
    def test_actual_readelf_and_loader_closure_model_free(self):
        with tempfile.TemporaryDirectory() as tmp:
            copied = Path(tmp) / "candidate.elf"
            copied.write_bytes(Path("/usr/bin/true").read_bytes())
            copied.chmod(0o600)
            record = capture.native_closure(copied)
            self.assertEqual(record["interpreter"]["soname"], "ld-linux-x86-64.so.2")
            self.assertIn("libc.so.6", record["needed"])
            self.assertIn("libc.so.6", record["resolved_sha256"])
            self.assertNotIn("/", json.dumps(record))
            private = Path(tmp) / "libfake.so"
            private.write_bytes(b"fake")
            with self.assertRaises(capture.Unavailable):
                capture.trusted_system_file(private)


class PublicationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "target").mkdir()
        self.destination = self.root / "target/asr-baseline-capture/123-1"
        self.output = self.root / "output"
        self.output.touch()
        self.data = elf()
        self.record = {"elf_sha256": capture.digest(self.data)}
        self.source = Path("/tmp/gigastt-asr-revisions-reviewed/candidate")
        self.enterContext(patch.object(capture, "native_closure", return_value={"needed": ["libc.so.6"]}))

    def publish(self):
        capture.publish_capture(self.data, self.record, self.source, self.destination, self.output)

    def test_exact_two_file_payload_and_current_output_only(self):
        self.publish()
        self.assertEqual({p.name for p in self.destination.iterdir()}, {"candidate.elf", "attestation.json"})
        self.assertEqual((self.destination / "candidate.elf").read_bytes(), self.data)
        self.assertEqual(self.output.read_text(), "captured=true\n")
        self.output.write_text("")
        with self.assertRaises(capture.Unavailable):
            self.publish()
        self.assertEqual(self.output.read_text(), "")

    def test_failed_native_privacy_or_output_leaves_no_payload(self):
        with patch.object(capture, "native_closure", side_effect=capture.Unavailable("native changed")):
            with self.assertRaises(capture.Unavailable):
                self.publish()
        self.assertFalse(self.destination.exists())
        self.assertEqual(self.output.read_text(), "")
        with patch.object(capture.os, "fsync", side_effect=OSError("write failed")):
            with self.assertRaises(OSError):
                self.publish()
        self.assertFalse(self.destination.exists())
        self.assertEqual(self.output.read_text(), "")
        self.data = elf(b"/home/unknown/private")
        self.record["elf_sha256"] = capture.digest(self.data)
        with self.assertRaises(capture.Unavailable):
            self.publish()
        self.assertFalse(self.destination.exists())

    def test_native_inspection_cannot_change_attested_main_elf(self):
        def changed(binary):
            binary.write_bytes(self.data + b"changed")
            return {"needed": ["libc.so.6"]}

        with patch.object(capture, "native_closure", side_effect=changed):
            with self.assertRaises(capture.Unavailable):
                self.publish()
        self.assertFalse(self.destination.exists())
        self.assertEqual(self.output.read_text(), "")

    def test_nonhosted_or_ordinary_comparison_does_not_capture(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(capture, "candidate_evidence") as evidence:
            capture.capture(BASE)
        evidence.assert_not_called()
        self.assertFalse(self.destination.exists())


class WorkflowTests(unittest.TestCase):
    def test_default_off_and_physical_only_capture_gate(self):
        workflow = (capture.ROOT / ".github/workflows/ci.yml").read_text()
        option = workflow.split("      asr_baseline_capture:\n", 1)[1].split("\nenv:", 1)[0]
        self.assertIn("default: false", option)
        compare = workflow.split("      - name: Compare full ASR revisions\n", 1)[1].split("\n      - name:", 1)[0]
        self.assertIn("id: physical_compare", compare)
        self.assertIn("if: steps.identity.outputs.reused != 'true'", compare)
        step = workflow.split("      - name: Capture exact ASR candidate for transport research\n", 1)[1].split("\n      - name:", 1)[0]
        self.assertIn("inputs.asr_baseline_capture && success() && steps.physical_compare.outcome == 'success'", step)
        upload = workflow.split("      - name: Upload optional ASR candidate capture\n", 1)[1].split("\n      - uses:", 1)[0]
        self.assertIn("steps.asr_capture.outcome == 'success' && steps.asr_capture.outputs.captured == 'true'", upload)
        self.assertIn("target/asr-baseline-capture/${{ github.run_id }}-${{ github.run_attempt }}", upload)
        self.assertIn("retention-days: 7", upload)
        self.assertIn("overwrite: false", upload)


if __name__ == "__main__":
    unittest.main()
