#!/usr/bin/env python3
"""Model-free qualification scope and failure-path tests."""
import copy
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import importlib.util
import hashlib
import json
import tarfile
import asr_probe_research_preflight as preflight
import asr_probe_qualification as q
from performance_identity import ORT_STATIC

HARNESS = Path(__file__).with_name('asr-revision-probe.rs').read_bytes()


class Qualification(unittest.TestCase):
    def test_body_exact(self):
        self.assertEqual(q.external_probe(HARNESS).replace(q.HEADER, b'use super::*;\n'), HARNESS)
        with self.assertRaises(ValueError):
            q.external_probe(HARNESS + b'\n')

    def test_role_overlay_real_git(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            def git(*args):
                return subprocess.check_output(['git', '-C', tmp, *args], stderr=subprocess.DEVNULL)
            git('init', '-q')
            for p in (q.MODULE, q.OUTER.with_name('fixture.rs')):
                (repo / p).parent.mkdir(parents=True, exist_ok=True)
                (repo / p).write_text('// original\n')
            git('add', '.')
            git('-c', 'user.name=fixture', '-c', 'user.email=fixture@example.invalid', 'commit', '-qm', 'fixture')
            with patch.object(q, 'SOURCE', git('rev-parse', 'HEAD').decode().strip()), patch.object(
                    q, 'TREE', git('rev-parse', 'HEAD^{tree}').decode().strip()):
                self.assertEqual(q.role_overlay(repo, 'base', HARNESS)['probe_sha256'], q.PROBE_SHA)
                self.assertEqual((repo / q.INNER).read_bytes(), HARNESS)
                self.assertEqual((repo / q.MODULE).read_bytes(), b'// original\n' + q.DECLARATION)
                with self.assertRaises(ValueError):
                    q.role_overlay(repo, 'candidate', HARNESS)
                # Cleanup only the isolated synthetic directory.
                (repo / q.INNER).unlink()
                (repo / q.MODULE).write_text('// original\n')
                self.assertEqual(q.role_overlay(repo, 'candidate', HARNESS)['path'], q.OUTER.as_posix())
                self.assertEqual((repo / q.OUTER).read_bytes(), q.external_probe(HARNESS))

    def test_role_args_and_freshness(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tree = root / 'source'
            a, ac = q.build_role_args(tree, root / 'targets', 'base')
            b, bc = q.build_role_args(tree, root / 'targets', 'candidate')
            self.assertNotEqual(a, b)
            self.assertEqual(ac[-3:], ['--lib', '--no-run', '--message-format=json'])
            self.assertEqual(bc[-4:], ['--test', 'asr_revision_probe', '--no-run', '--message-format=json'])
            a.mkdir(parents=True)
            with self.assertRaises(ValueError):
                q.build_role_args(tree, root / 'targets', 'base')
            with self.assertRaises(ValueError):
                q.build_role_args(tree, tree / 'targets', 'candidate')

    def test_cargo_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tree = root / 'source'
            target = root / 'target'
            target.mkdir()
            binary = target / 'probe'
            binary.write_bytes(b'fixture')
            for side, kind, types, name, path in [
                    ('base', ['rlib'], ['rlib'], 'gigastt_core', 'crates/gigastt-core/src/lib.rs'),
                    ('candidate', ['test'], ['bin'], 'asr_revision_probe', q.OUTER.as_posix())]:
                row = {'reason': 'compiler-artifact', 'package_id': 'path+' + (tree/'crates/gigastt-core').as_uri()+'#2.24.0',
                       'executable': str(binary), 'profile': q.PROFILE, 'features': q.ROLE_FEATURES,
                       'fresh': False, 'target': {'name': name, 'kind': kind, 'crate_types': types,
                                                  'src_path': str(tree/path), 'test': True}}
                rows = [row, {'reason': 'build-finished', 'success': True}]
                self.assertEqual(q.executable(rows, tree, target, side), binary)
                for mutation in [{'fresh': True}, {'features': []}, {'profile': {'test': True}},
                                 {'executable': str(root/'other')}, {'package_id': 'other'}]:
                    with self.subTest(side=side, mutation=mutation), self.assertRaises((ValueError, FileNotFoundError)):
                        q.executable([{**row, **mutation}, rows[1]], tree, target, side)
                with self.assertRaises(ValueError):
                    q.executable(rows+[row], tree, target, side)
                with self.assertRaises(ValueError):
                    q.executable([row, {'reason': 'build-finished', 'success': False}], tree, target, side)

    def test_exact_test_count(self):
        for side, name in q.FILTERS.items():
            q.check_listing(f'{name}: test\n\n1 test, 0 benchmarks\n', side)
            q.check_invocation(f'running 1 test\ntest {name} ... ok\n\ntest result: ok. 1 passed; 0 failed; 0 ignored; 37 filtered out', side)
            with self.assertRaises(ValueError):
                q.check_listing(f'{name}: test\n\n2 tests, 0 benchmarks\n', side)
            with self.assertRaises(ValueError):
                q.check_invocation(f'test {name} ... FAILED', side)

    def test_exact_dispatch_scope_and_attempt(self):
        head = "c"*40
        env = {"EXPECTED_HEAD_SHA": head, "GITHUB_SHA": head,
               "GITHUB_REPOSITORY": "ekhodzitsky/gigastt", "GITHUB_RUN_ATTEMPT": "1",
               "GITHUB_EVENT_NAME": "workflow_dispatch", "GITHUB_REF": preflight.BRANCH,
               "BASE_SHA": q.SOURCE}
        receipts = {
            ("rev-parse", "HEAD"): head,
            ("rev-list", "--parents", "-n", "1", "HEAD"): f"{head} {q.SOURCE}",
            ("rev-parse", f"{q.SOURCE}^{{tree}}"): q.TREE,
            ("diff", "--name-only", q.SOURCE, "HEAD"): "\n".join(preflight.EXPECTED_FILES),
            ("status", "--porcelain", "--untracked-files=all"): "",
        }
        preflight.dispatch(env, lambda *a: receipts[a])
        for key in env:
            with self.subTest(key=key), self.assertRaises(ValueError):
                preflight.dispatch({**env, key: "unexpected"}, lambda *a: receipts[a])
        for key in receipts:
            with self.subTest(receipt=key), self.assertRaises(ValueError):
                preflight.dispatch(env, lambda *a: {**receipts, key: "unexpected"}[a])

    def test_cached_models_must_be_complete_and_manifest_free(self):
        spec = importlib.util.spec_from_file_location("asr", Path(__file__).with_name("asr-performance.py"))
        asr = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(asr)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            assets = copy.deepcopy(asr.ASSETS)
            for head, models in assets["models"].items():
                (root/head).mkdir()
                for name in models:
                    data = f"fixture {head}/{name}".encode()
                    models[name] = hashlib.sha256(data).hexdigest()
                    (root/head/name).write_bytes(data)
            with patch.object(asr, "ASSETS", assets), patch.object(asr, "provision_models") as provision:
                preflight.verify_cached_models(root, asr)
                manifest = root/asr.HEADS[0]/"manifest.toml"
                manifest.write_bytes(b"")
                with self.assertRaises(ValueError):
                    preflight.verify_cached_models(root, asr)
                manifest.unlink()
                file = root/asr.HEADS[0]/next(iter(assets["models"][asr.HEADS[0]]))
                file.write_bytes(b"corrupt")
                with self.assertRaises(ValueError):
                    preflight.verify_cached_models(root, asr)
                file.unlink()
                with self.assertRaises(ValueError):
                    preflight.verify_cached_models(root, asr)
                provision.assert_not_called()

    def test_encryption_inventory_only_bounded_receipts(self):
        spec = importlib.util.spec_from_file_location("seal", Path(__file__).with_name("encrypt-asr-probe-research.py"))
        seal = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(seal)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reports = root/"target/asr-revisions"
            reports.mkdir(parents=True)
            (reports/"base-build.stderr").write_text("synthetic")
            (reports/"report.json").write_text("{}")
            rows = seal.inventory(root)
            self.assertEqual(len(rows), 2)
            archive = root/"manifest.tar.gz"
            seal.archive(root, archive, rows)
            with tarfile.open(archive) as f:
                self.assertEqual(set(f.getnames()), {r["path"] for r in rows} | {"evidence-manifest.json"})
            unsafe = reports/"unsafe.bin"
            unsafe.write_bytes(b"")
            with self.assertRaises(ValueError):
                seal.inventory(root)
            unsafe.unlink()
            (reports/"link.log").symlink_to(reports/"report.json")
            with self.assertRaises(ValueError):
                seal.inventory(root)

    def test_research_wrapper_no_production_writes(self):
        source = Path(__file__).resolve().parents[1]
        text = (source/".github/workflows/ci.yml").read_text()
        self.assertIn("timeout-minutes: 60", text)
        self.assertIn("save-if: false", text)
        self.assertIn("fail-on-cache-miss: true", text)
        self.assertNotIn("--provision-models", text)
        self.assertNotIn("statuses: write", text)
        self.assertNotIn("contents: write", text)
        self.assertNotIn("actions/cache/save", text)
        self.assertEqual(text.count("actions/upload-artifact@"), 1)
        self.assertIn("asr-probe-evidence.tar.gz.age", text)
        self.assertIn('--base "$BASE_SHA" --candidate "$BASE_SHA" --qualify-dedicated-probe', text)

    def test_verify_raw_receipt_and_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = {"qualification_roles": {}}
            for side in q.FILTERS:
                tree = root/"gigastt-asr-revisions-fixture"/side
                target = root/"target"/"asr-probe-qualification"/side/q.SOURCE
                binary = target/"release"/"deps"/"probe"
                binary.parent.mkdir(parents=True)
                binary.write_bytes(side.encode())
                if side == "base":
                    kind, types, name, source = ["rlib"], ["rlib"], "gigastt_core", "crates/gigastt-core/src/lib.rs"
                else:
                    kind, types, name, source = ["test"], ["bin"], "asr_revision_probe", q.OUTER.as_posix()
                row = {"reason": "compiler-artifact", "package_id": "path+"+(tree/"crates/gigastt-core").as_uri()+"#2.24.0",
                       "profile": q.PROFILE, "features": q.ROLE_FEATURES, "fresh": False,
                       "target": {"kind": kind, "crate_types": types, "name": name, "src_path": str(tree/source), "test": True},
                       "executable": str(binary)}
                raw = ("\n".join(map(json.dumps, [row, {"reason": "build-finished", "success": True}]))+"\n").encode()
                (root/f"{side}-build.jsonl").write_bytes(raw)
                command = ["cargo", "test", "--manifest-path", str(tree/"Cargo.toml"), "--target-dir", str(target),
                           "-p", "gigastt-core", "--release", "--locked"]
                command += ["--lib"] if side == "base" else ["--test", "asr_revision_probe"]
                report["qualification_roles"][side] = {
                    "command": command+["--no-run", "--message-format=json"],
                    "build_jsonl_sha256": q.digest(raw), "binary_sha256": q.digest(binary.read_bytes()),
                    "native_ort_sha256": ORT_STATIC}
            with patch.object(q, "native_ort", return_value=ORT_STATIC):
                q.verify_build_receipts(report, root)
                modified = copy.deepcopy(report)
                modified["qualification_roles"]["candidate"]["command"].append("--all-features")
                with self.assertRaises(ValueError):
                    q.verify_build_receipts(modified, root)
                (root/"candidate-build.jsonl").write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    q.verify_build_receipts(report, root)

    def test_original_functional_suite_with_research_driver(self):
        # The production-only workflow topology assertion is executed on
        # immutable source by the research workflow's separate complete suite.
        spec = importlib.util.spec_from_file_location("old_checks", Path(__file__).with_name("test-asr-performance.py"))
        old = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)
        tests = unittest.TestSuite(test for cls in unittest.defaultTestLoader.loadTestsFromModule(old)
                                   for test in cls if test._testMethodName != "test_ci_and_release_require_comparison")
        self.assertEqual(tests.countTestCases(), 24)
        result = unittest.TestResult()
        tests.run(result)
        self.assertTrue(result.wasSuccessful(), (result.errors, result.failures))

    def test_compile_acceptance(self):
        roles = {}
        for side in q.FILTERS:
            roles[side] = dict(source=q.SOURCE, tree=q.TREE, filter=q.FILTERS[side],
                               path=(q.INNER if side == 'base' else q.OUTER).as_posix(),
                               probe_sha256=q.PROBE_SHA if side == 'base' else q.digest(q.external_probe(HARNESS)),
                               native_ort_sha256=ORT_STATIC, binary_sha256=side, build_jsonl_sha256="a"*64,
                               compile_seconds=100 if side == 'base' else 80)
        report = dict(revisions={'base': q.SOURCE, 'candidate': q.SOURCE},
                      applied_text_reviews=[], qualification_roles=roles,
                      cpu_affinity=[0, 1], harness_sha256=q.PROBE_SHA,
                      qualification_toolchain={
                          'rustc': 'commit-hash: 20ddd01716a87c0fcf06ae4752d85a4abc15bcdf\nhost: x86_64-unknown-linux-gnu\nrelease: 1.100.1',
                          'cargo': 'cargo 1.100.1 (3acc79c0c 2026-11-05)'},
                      binary_sha256={'base': 'base', 'candidate': 'candidate'})
        self.assertEqual(q.check_qualification(report), 0.8)
        for top, value in [('cpu_affinity', [0]), ('harness_sha256', 'changed'), ('qualification_toolchain', {'rustc': 'wrong', 'cargo': 'wrong'})]:
            with self.subTest(top=top), self.assertRaises(ValueError):
                q.check_qualification({**report, top: value})
        for field, value in [('compile_seconds', 81), ('compile_seconds', float('nan')),
                             ('compile_seconds', True), ('compile_seconds', 0),
                             ('probe_sha256', 'wrong'), ('binary_sha256', 'wrong'),
                             ('native_ort_sha256', 'wrong'), ('source', 'wrong')]:
            bad = copy.deepcopy(report)
            bad['qualification_roles']['candidate'][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                q.check_qualification(bad)


if __name__ == '__main__':
    unittest.main()
