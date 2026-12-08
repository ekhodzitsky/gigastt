"""Model-free controls for the prospective speaker reuse qualification."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import tarfile
import subprocess
import unittest
from unittest.mock import Mock, patch

import speaker_reuse_diagnostic as diag
import speaker_reuse_provenance as provenance


def oracle_record():
    return {
        "load_seconds": 1.0, "candidate_seconds": 0.8, "oracle_seconds": 1.0,
        "ratio": 0.8, "clips": 9, "intra_threads": 1, "onnx_runtime": "ORT",
        "rounds": 7, "candidate_round_seconds": [0.8] * 7,
        "oracle_round_seconds": [1.0] * 7,
    }


def oracle_log(record=None):
    record = oracle_record() if record is None else record
    legacy = {
        "legacy_seconds": 1.2, "oracle_seconds": 1.0, "ratio": 1.2,
        "legacy_round_seconds": [1.2] * 7, "oracle_round_seconds": [1.0] * 7,
    }
    return "\n".join([
        "running 1 test",
        "legacy tract control " + json.dumps(legacy),
        'single-thread CPU control {"intra_threads":1,"seconds":1.0}',
        "speaker performance " + json.dumps(record),
        "test " + diag.ORACLE + " ... ok",
        "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 10 filtered out; finished in 0.01s",
    ])


def resource_log(backend="production", **changes):
    record = {"backend": backend, "load_seconds": 1.0, "rss_kib": 100,
              "peak_rss_kib": 110, "pool_size": 4}
    record.update(changes)
    return "\n".join([
        "running 1 test", "speaker resources " + json.dumps(record),
        "test " + diag.RESOURCE + " ... ok",
        "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 10 filtered out; finished in 0.01s",
    ])


def complete_group():
    return {
        label: diag.parse_log(oracle_log() if label == "oracle" else resource_log(label), label)
        for label, _ in diag.GROUP
    }


class ResultTests(unittest.TestCase):
    def test_valid_oracle_and_each_resource(self):
        self.assertEqual(diag.parse_log(oracle_log(), "oracle")["ratio"], 0.8)
        for backend in ("production", "legacy-tract"):
            self.assertEqual(diag.parse_log(resource_log(backend), backend)["pool_size"], 4)

    def test_listing_must_be_exactly_one_test(self):
        diag.verify_listing(diag.ORACLE + ": test\n\n1 test, 0 benchmarks\n", diag.ORACLE)
        for output in ("0 tests, 0 benchmarks", diag.ORACLE + ": test\nother: test",
                       diag.RESOURCE + ": test", diag.ORACLE + ": test\nother: benchmark"):
            with self.subTest(output=output), self.assertRaises(ValueError):
                diag.verify_listing(output, diag.ORACLE)

    def test_no_missing_duplicate_or_malformed_result(self):
        log = oracle_log()
        for bad in (log.replace("speaker performance ", "missing "),
                    log + "\nspeaker performance " + json.dumps(oracle_record()),
                    log.replace("1 passed; 0 failed", "0 passed; 0 failed"),
                    log.replace("running 1 test", "running 0 tests"),
                    log.replace(diag.ORACLE, "wrong_test"),
                    log.replace('"ratio": 0.8', '"ratio": 0.8, "ratio": 0.8'),
                    log.replace("legacy tract control ", "missing "),
                    log.replace("single-thread CPU control ", "missing "),
                    log.replace('"ratio": 0.8', '"ratio": NaN')):
            with self.subTest(log=bad), self.assertRaises(ValueError):
                diag.parse_log(bad, "oracle")

    def test_oracle_checks_original_seven_round_ratio_and_consistency(self):
        for changes in ({"ratio": 1.21}, {"ratio": 0.7}, {"rounds": 6},
                        {"candidate_round_seconds": [0.8] * 6}, {"clips": 8},
                        {"intra_threads": True}, {"candidate_seconds": 0.0}):
            record = oracle_record()
            record.update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                diag.parse_log(oracle_log(record), "oracle")

    def test_resource_checks_backend_pool_and_rss(self):
        for bad in (resource_log("legacy-tract"), resource_log(peak_rss_kib=99),
                    resource_log(pool_size=3), resource_log(rss_kib=True),
                    resource_log(load_seconds=0)):
            with self.subTest(log=bad), self.assertRaises(ValueError):
                diag.parse_log(bad, "production")

    def test_compare_three_groups_and_regression_bound(self):
        original = [complete_group() for _ in range(3)]
        candidate = copy.deepcopy(original)
        diag.compare(original, candidate)
        for field, value in (("rss_kib", 111), ("peak_rss_kib", 122),
                             ("load_seconds", 1.21)):
            changed = copy.deepcopy(candidate)
            for group in changed:
                group["production"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                diag.compare(original, changed)
        changed = copy.deepcopy(candidate)
        changed[0]["oracle"]["onnx_runtime"] = "other"
        with self.assertRaises(ValueError):
            diag.compare(original, changed)
        with self.assertRaises(ValueError):
            diag.compare(original[:2], candidate)


class ProvenanceTests(unittest.TestCase):
    def test_actual_core_rlib_cargo_artifact_shape(self):
        # Cargo reports the explicitly declared rlib crate type as target.kind
        # (not "lib"), even though this executable is a libtest harness.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "gigastt_core-test"
            binary.write_bytes(b"synthetic executable")
            profile = {"debug_assertions": False, "debuginfo": 0, "opt_level": "3",
                       "overflow_checks": False, "test": True}
            features = ["async-pool", "default", "diarization", "file-decode", "net", "quantize"]
            artifact = {"reason": "compiler-artifact", "executable": str(binary),
                        "target": {"name": "gigastt_core", "kind": ["rlib"],
                                   "crate_types": ["rlib"], "edition": "2024",
                                   "doc": True, "doctest": True, "test": True},
                        "fresh": False, "features": features, "profile": profile}
            log = root / "cargo.jsonl"
            log.write_text(json.dumps(artifact) + "\n")
            receipt = {"target_dir": str(root), "executables": [{
                "path": str(binary), "sha256": provenance.file_digest(binary),
                "test": True, "kind": ["rlib"], "target": "gigastt_core",
            }]}
            self.assertEqual(provenance.test_artifact(receipt), binary)
            self.assertEqual(provenance.cargo_test_signature(log, binary),
                             {"features": features, "profile": profile})
            receipt["executables"][0]["kind"] = ["lib"]
            with self.assertRaises(ValueError):
                provenance.test_artifact(receipt)
            artifact["target"]["kind"] = ["lib"]
            log.write_text(json.dumps(artifact) + "\n")
            with self.assertRaises(ValueError):
                provenance.cargo_test_signature(log, binary)

    def test_artifact_is_exact_test_and_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)
            binary = target / "test"
            binary.write_bytes(b"ELF fixture")
            receipt = {"target_dir": str(target), "executables": [{
                "path": str(binary), "sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
                "test": True, "kind": ["rlib"], "target": "gigastt_core",
            }]}
            self.assertEqual(diag.test_artifact(receipt), binary)
            binary.write_bytes(b"altered")
            with self.assertRaises(ValueError):
                diag.test_artifact(receipt)
            receipt["executables"] *= 2
            with self.assertRaises(ValueError):
                diag.test_artifact(receipt)

    def test_static_ort_archive_receipt_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "libonnxruntime.a"
            archive.write_bytes(b"one")
            log = root / "cargo.jsonl"
            record = {"reason": "build-script-executed",
                      "package_id": "registry+https://example.invalid#ort-sys@2.0.0-rc.15",
                      "linked_libs": ["static=onnxruntime", "stdc++"],
                      "linked_paths": ["native=" + str(root)]}
            log.write_text(json.dumps(record) + "\n")
            result = provenance.ort_archive(log)
            self.assertEqual(result["sha256"], hashlib.sha256(b"one").hexdigest())
            for changes in ({"linked_libs": ["dylib=onnxruntime"]},
                            {"package_id": "registry+https://example.invalid#ort-sys@2.0.0-rc.14"},
                            {"linked_paths": ["native=/missing"]}):
                log.write_text(json.dumps({**record, **changes}) + "\n")
                with self.assertRaises(ValueError):
                    provenance.ort_archive(log)

    def test_existing_nested_role_is_distinct_and_signature_is_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old_target = root / "target"
            revision = "a" * 40
            harness_sha = "b" * 64
            new_target = old_target / "speaker-builds/candidate" / revision / harness_sha
            archive = root / "libonnxruntime.a"
            archive.write_bytes(b"ORT")
            roles = []
            for label, target, injected in (("ordinary", old_target, False),
                                             ("injected", new_target, True)):
                target.mkdir(parents=True, exist_ok=True)
                binary = target / "release/test"
                binary.parent.mkdir()
                binary.write_bytes(label.encode())
                identity = {"injected": injected, "revision": revision, "tree": "c" * 40,
                            "inputs": {str(provenance.HARNESS): harness_sha},
                            "tracked_diff_sha256": "d" * 64 if injected else "e" * 64}
                artifact = {"reason": "compiler-artifact", "executable": str(binary),
                            "target": {"name": "gigastt_core", "kind": ["rlib"]},
                            "fresh": False, "features": ["file-decode"], "profile": {"test": True}}
                event = {"reason": "build-script-executed",
                         "package_id": "registry+https://example.invalid#ort-sys@2.0.0-rc.15",
                         "linked_libs": ["static=onnxruntime"], "linked_paths": ["native=" + str(root)]}
                log = root / (label + ".jsonl")
                log.write_text("\n".join(map(json.dumps, (artifact, event))) + "\n")
                roles.append({
                    "identity": identity, "source": str(root / label),
                    "source_revision": revision, "source_tree": identity["tree"],
                    "tracked_diff_sha256": identity["tracked_diff_sha256"],
                    "build_identity": {"cargo_args": provenance.BUILD_ARGS},
                    "target_dir": str(target),
                    "executables": [{"path": str(binary), "sha256": provenance.file_digest(binary),
                                     "test": True, "target": "gigastt_core", "kind": ["rlib"],
                                     "fresh": False}],
                    "cargo_jsonl": str(log), "cargo_jsonl_sha256": provenance.file_digest(log),
                    "ort_archive": provenance.ort_archive(log),
                    "cargo_test_signature": provenance.cargo_test_signature(log, binary),
                })
            original, injected = roles
            copied = root / "copied"
            copied.write_bytes(Path(injected["executables"][0]["path"]).read_bytes())
            identities = {Path(role["source"]): role["identity"] for role in roles}
            with patch.object(provenance, "source_identity",
                              side_effect=lambda source, *_: identities[source]):
                provenance.verify_roles(original, injected, copied)
                bad = copy.deepcopy(injected)
                bad["target_dir"] = str(old_target)
                with self.assertRaises(ValueError):
                    provenance.verify_roles(original, bad, copied)
                bad = copy.deepcopy(injected)
                bad["cargo_test_signature"]["features"] = []
                with self.assertRaises(ValueError):
                    provenance.verify_roles(original, bad, copied)
                copied.write_bytes(b"mutated")
                with self.assertRaises(ValueError):
                    provenance.verify_roles(original, injected, copied)

    def test_source_only_exact_injection_is_permitted(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            for rel in (*provenance.INPUTS, provenance.MODULE):
                path = source / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(str(rel).encode() + b"\n")
            subprocess.run(["git", "init", "-q", str(source)], check=True)
            subprocess.run(["git", "-C", str(source), "add", "."], check=True)
            subprocess.run(["git", "-C", str(source), "-c", "user.name=Test",
                            "-c", "user.email=test@example.invalid", "commit", "-qm", "pin"],
                           check=True)
            ordinary = provenance.source_identity(source, False)
            module = source / provenance.MODULE
            module.write_bytes(module.read_bytes() + provenance.INJECTION)
            harness = source / provenance.HARNESS_FILE
            harness.write_bytes((source / provenance.HARNESS).read_bytes())
            injected = provenance.source_identity(source, True)
            self.assertEqual(ordinary["revision"], injected["revision"])
            self.assertEqual(ordinary["inputs"], injected["inputs"])
            with self.assertRaises(ValueError):
                provenance.source_identity(source, False)
            harness.write_bytes(b"wrong harness")
            with self.assertRaises(ValueError):
                provenance.source_identity(source, True)
            harness.write_bytes((source / provenance.HARNESS).read_bytes())
            (source / "extra").write_bytes(b"unexpected")
            with self.assertRaises(ValueError):
                provenance.source_identity(source, True)

    def test_closure_hashes_paths_and_rejects_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "libfake.so"
            file.write_bytes(b"one")
            raw = f"linux-vdso.so.1 (0x1234)\nlibfake.so => {file} (0x2345)\n"
            result = diag.parse_linkage(raw)
            self.assertEqual(result["libfake.so"]["sha256"], hashlib.sha256(b"one").hexdigest())
            file.write_bytes(b"two")
            self.assertNotEqual(result, diag.parse_linkage(raw))
            for bad in ("libx.so => not found", "garbage", raw + raw, ""):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    diag.parse_linkage(bad)


class BudgetTests(unittest.TestCase):
    def test_deadline_clips_timeout_and_stops(self):
        clock = Mock(side_effect=[0.0, 320.0, 480.0])
        budget = diag.Budget(clock=clock)
        self.assertEqual(budget.timeout(), 160.0)
        with self.assertRaises(TimeoutError):
            budget.timeout()

    def test_alternating_schedule_exactly_18_processes(self):
        schedule = list(diag.schedule())
        self.assertEqual(len(schedule), 18)
        self.assertEqual(schedule[0], (0, "ordinary", "oracle", diag.ORACLE))
        self.assertEqual(schedule[6], (1, "injected", "oracle", diag.ORACLE))
        self.assertEqual(schedule[12], (2, "ordinary", "oracle", diag.ORACLE))
        self.assertEqual(len(set(schedule)), len(schedule))


class DriverTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.ordinary = {"source": str(self.root / "ordinary")}
        self.injected = {"source": str(self.root / "injected")}
        self.package = self.root / "ordinary/crates/gigastt-core"
        self.package.mkdir(parents=True)
        self.old, self.original, self.copy = [self.root / name for name in ("old", "original", "copy")]
        for binary in (self.old, self.original, self.copy):
            binary.write_bytes(b"binary")
        self.witness = {"binary": str(self.old), "binary_sha256": provenance.file_digest(self.old),
                        "cwd": str(self.package), "args": [diag.ORACLE, "--ignored", "--exact", "--list"],
                        "library_path": "/tmp/witnessed-lib"}
        self.lib = self.root / "libfixture.so"
        self.lib.write_bytes(b"native")
        model = self.root / ".gigastt/models/wespeaker_resnet34.onnx"
        model.parent.mkdir(parents=True)
        model.write_bytes(b"model")
        self.calls = []
        self.failure = None
        self.env_patch = patch.dict(os.environ, {"HOME": str(self.root)}, clear=True)
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)
        for name, replacement in (
                ("verify_roles", self.verified_roles),
                ("MODEL_SHA", provenance.file_digest(model))):
            context = patch.object(diag, name, replacement)
            context.start()
            self.addCleanup(context.stop)

    def verified_roles(self, *args):
        return self.old, self.original, self.copy

    def invoke(self, args, *, env, cwd, **kwargs):
        if args[0] == "ldd":
            return subprocess.CompletedProcess(args, 0, f"libfixture.so => {self.lib} (0x123)\n")
        if "--list" in args:
            return subprocess.CompletedProcess(args, 0, args[1] + ": test\n\n1 test, 0 benchmarks\n")
        side = "ordinary" if args[0] == str(self.old) else "injected"
        label = env.get("GIGASTT_SPEAKER_RESOURCE_BACKEND", "oracle")
        self.assertEqual(args[2:], ["--ignored", "--exact", "--test-threads=1", "--nocapture"])
        self.assertEqual(cwd, str(self.package) if side == "ordinary" else self.ordinary["source"])
        self.assertEqual(env.get("LD_LIBRARY_PATH"), "/tmp/witnessed-lib" if side == "ordinary" else None)
        self.calls.append((side, label))
        if len(self.calls) == 4 and self.failure == "process":
            return subprocess.CompletedProcess(args, 1, "failed test")
        if len(self.calls) == 4 and self.failure == "timeout":
            raise subprocess.TimeoutExpired(args, 1.0, output=b"partial timeout output")
        output = oracle_log() if label == "oracle" else resource_log(label)
        return subprocess.CompletedProcess(args, 0, output)

    def run_diagnostic(self):
        with patch.object(diag.subprocess, "run", side_effect=self.invoke):
            return diag.qualify(self.ordinary, self.injected, self.copy, self.witness, self.root / "results")

    def test_exact_witness_and_all_processes(self):
        report = self.run_diagnostic()
        self.assertEqual(report["status"], "pass")
        self.assertEqual(self.calls, [(side, label) for _, side, label, _ in diag.schedule()])
        self.assertEqual(len(list((self.root / "results").glob("*-oracle.log"))), 6)

    def test_mismatch_witness_stops_before_any_test(self):
        self.witness["binary_sha256"] = "wrong"
        with self.assertRaises(ValueError):
            self.run_diagnostic()
        self.assertEqual(self.calls, [])

    def test_child_failure_preserves_partial_report_and_stops(self):
        self.failure = "process"
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_diagnostic()
        report = json.loads((self.root / "results/report.json").read_text())
        self.assertEqual(report["status"], "failed")
        self.assertEqual(len(self.calls), 4)
        self.assertEqual((self.root / "results/0-injected-oracle.log").read_text(), "failed test")

    def test_timeout_preserves_partial_output_and_stops(self):
        self.failure = "timeout"
        with self.assertRaises(subprocess.TimeoutExpired):
            self.run_diagnostic()
        report = json.loads((self.root / "results/report.json").read_text())
        self.assertEqual(report["status"], "failed")
        self.assertEqual(len(self.calls), 4)
        self.assertEqual((self.root / "results/0-injected-oracle.log").read_bytes(), b"partial timeout output")


class ResearchIntegrationTests(unittest.TestCase):
    def test_workflow_has_only_guarded_read_only_speaker_job(self):
        workflow = (Path(__file__).resolve().parents[1] / ".github/workflows/ci.yml").read_text()
        self.assertNotIn("statuses: write", workflow)
        self.assertNotIn("manual-statuses.py", workflow)
        self.assertNotIn("push:", workflow)
        self.assertNotIn("pull_request:", workflow)
        self.assertIn("workflow_dispatch:", workflow)
        self.assertIn('test "$GITHUB_REF" = refs/heads/research/speaker-reuse-rlib', workflow)
        self.assertIn('test "$GITHUB_SHA" = "$EXPECTED_HEAD_SHA"', workflow)
        self.assertIn("timeout-minutes: 60", workflow)
        self.assertIn("save-if: false", workflow)
        self.assertIn("uses: actions/cache/restore@v6", workflow)
        jobs = workflow.split("\njobs:\n", 1)[1]
        self.assertEqual([line for line in jobs.splitlines()
                          if line.startswith("  ") and not line.startswith("   ")],
                         ["  speaker-performance:"])
        self.assertEqual(workflow.count("receipt = build_speaker_role("), 1)
        self.assertEqual(workflow.count("--verify-ordinary"), 4)
        self.assertIn('for backend in production legacy-tract; do', workflow)
        self.assertIn("target/speaker-ordinary/", workflow)
        self.assertIn("target/speaker-revisions/", workflow)
        upload = workflow.split("- name: Upload ciphertext only", 1)[1]
        self.assertIn("if: always() && steps.encrypt.outcome == 'success'", upload)
        self.assertIn("path: ${{ runner.temp }}/speaker-encrypted/speaker-evidence.tar.gz.age", upload)
        self.assertNotIn("speaker-performance.log", upload)
        self.assertNotIn("target/speaker-ordinary", upload)
        self.assertNotIn("target/speaker-revisions", upload)
        self.assertNotIn("| tee", workflow)
        self.assertIn("if: always() && steps.evidence_crypto.outcome == 'success'", workflow)
        self.assertIn('test "$GITHUB_RUN_ATTEMPT" = 1', workflow)
        self.assertIn("evidence_recipient:", workflow)

    def test_extra_diagnostics_after_original_gate_and_before_cleanup(self):
        comparator = (Path(__file__).resolve().parent / "compare-speaker-revisions.py").read_text()
        self.assertLess(comparator.index("for round_index in range(7):"),
                        comparator.index("'speaker-revisions',"))
        self.assertLess(comparator.index("'speaker-revisions',"),
                        comparator.index("qualify(json.loads("))
        self.assertLess(comparator.index("qualify(json.loads("),
                        comparator.index("finally:"))
        self.assertIn("if diagnostic and label == 'candidate':", comparator)
        self.assertEqual(comparator.count("build_speaker_role(tree"), 1)
        self.assertIn("original-gate-passed.json", comparator)
        self.assertIn("if bool(args.reuse_qualification_receipt) != bool(args.reuse_qualification_witness):",
                      comparator)

    def test_fresh_ordinary_artifact_check_rejects_recompile(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "libtest"
            binary.write_bytes(b"fixture")
            artifact = {"reason": "compiler-artifact", "executable": str(binary),
                        "target": {"name": "gigastt_core", "kind": ["rlib"]},
                        "fresh": True, "features": ["file-decode"], "profile": {"test": True}}
            receipt = {"target_dir": str(root), "executables": [{
                "path": str(binary), "sha256": provenance.file_digest(binary),
                "test": True, "kind": ["rlib"], "target": "gigastt_core",
            }], "cargo_test_signature": {"features": ["file-decode"], "profile": {"test": True}}}
            receipt_path, log = root / "receipt.json", root / "cargo.jsonl"
            receipt_path.write_text(json.dumps(receipt))
            log.write_text(json.dumps(artifact) + "\n")
            provenance.verify_ordinary_reuse(receipt_path, log)
            artifact["fresh"] = False
            log.write_text(json.dumps(artifact) + "\n")
            with self.assertRaises(ValueError):
                provenance.verify_ordinary_reuse(receipt_path, log)


class EncryptedEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).with_name("encrypt-speaker-research.py")
        spec = importlib.util.spec_from_file_location("speaker_encryption", path)
        cls.sealer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.sealer)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        directory = self.root / "target/speaker-revisions/reuse-qualification"
        directory.mkdir(parents=True)
        self.evidence = directory / "report.json"
        self.evidence.write_text('{"synthetic": true}\n')
        self.unrelated = self.root / "target/private-key.txt"
        self.unrelated.write_text("synthetic unrelated file")
        (self.root / "speaker-performance.log").write_text("test output")

    def test_archive_allowlist_exact_and_manifest_matches(self):
        records = self.sealer.inventory(self.root)
        output = self.root / "archive.tar.gz"
        self.sealer.archive(self.root, output, records)
        with tarfile.open(output, "r:gz") as evidence:
            self.assertEqual(set(evidence.getnames()), {record["path"] for record in records}
                             | {"evidence-manifest.json"})
            manifest = json.load(evidence.extractfile("evidence-manifest.json"))
            self.assertEqual(manifest, records)
            for item in manifest:
                self.assertEqual(hashlib.sha256(evidence.extractfile(item["path"]).read()).hexdigest(),
                                 item["sha256"])
        self.assertNotIn(str(self.unrelated.relative_to(self.root)),
                         {item["path"] for item in records})

    def test_reject_nonregular_unexpected_and_excessive_evidence(self):
        with patch.object(self.sealer, "LIMIT", 1):
            with self.assertRaises(ValueError):
                self.sealer.inventory(self.root)
        link = self.evidence.with_name("escape.log")
        link.symlink_to(self.unrelated)
        with self.assertRaises(ValueError):
            self.sealer.inventory(self.root)
        link.unlink()
        extra = self.evidence.with_name("unexpected.key")
        extra.write_text("synthetic")
        with self.assertRaises(ValueError):
            self.sealer.inventory(self.root)
        extra.unlink()
        os.link(self.evidence, link)
        with self.assertRaises(ValueError):
            self.sealer.inventory(self.root)

    def test_recipient_pin_and_encryption_failure_no_plaintext(self):
        synthetic = "age1" + "q" * 58
        executable = self.root / "age"
        executable.write_bytes(b"synthetic executable")
        with patch.dict(os.environ, {"EVIDENCE_RECIPIENT": synthetic}, clear=True):
            with self.assertRaises(ValueError):
                self.sealer.recipient()
            with patch.object(self.sealer, "RECIPIENT_SHA256",
                              hashlib.sha256(synthetic.encode()).hexdigest()), \
                 patch.object(self.sealer, "AGE_SHA256",
                              hashlib.sha256(executable.read_bytes()).hexdigest()), \
                 patch.object(self.sealer.subprocess, "run",
                              side_effect=subprocess.CalledProcessError(1, "age")), \
                 patch.object(self.sealer.os, "umask"):
                self.assertEqual(self.sealer.recipient(), synthetic)
                destination = self.root / "sealed"
                with self.assertRaises(subprocess.CalledProcessError):
                    self.sealer.encrypt(self.root, destination, executable)
                self.assertEqual(list(destination.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
