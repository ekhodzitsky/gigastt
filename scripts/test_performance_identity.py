"""Model-free controls for the conservative performance identity lane."""
import io
import os
import re
import zipfile
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import performance_identity as p


class IdentityTests(unittest.TestCase):
    def test_only_reviewed_modified_paths(self):
        p.check_paths([("M", "scripts/feature_powerset.py"), ("M", "docs/performance-regressions.md")])
        for item in [("A", "scripts/feature_powerset.py"), ("D", "docs/performance-regressions.md"),
                     ("M", "Cargo.lock"), ("M", "crates/gigastt-core/build.rs"),
                     ("M", "docs/examples/model.toml"), ("M", "scripts/performance_identity.py")]:
            with self.subTest(item=item), self.assertRaises(p.NotIdentical):
                p.check_paths([item])

    def test_workflow_change_requires_physical(self):
        with self.assertRaises(p.NotIdentical):
            p.check_paths([("M", p.WORKFLOW)])

    def test_run_identity(self):
        run = {"id": 7, "workflow_id": 9, "path": p.WORKFLOW, "event": "workflow_dispatch",
               "status": "completed", "conclusion": "success", "run_attempt": 1,
               "head_sha": "a"*40, "repository": {"full_name": "owner/repo"},
               "head_repository": {"full_name": "owner/repo"}}
        p.check_run(run, "owner/repo", 9, "a"*40)
        for key, changed in [("head_sha", "b"*40), ("workflow_id", 8), ("event", "push"),
                             ("conclusion", "failure"), ("run_attempt", 0),
                             ("head_repository", {"full_name": "fork/repo"})]:
            with self.subTest(key=key), self.assertRaises(p.NotIdentical):
                p.check_run({**run, key: changed}, "owner/repo", 9, "a"*40)

    def test_physical_jobs_not_inherited(self):
        jobs = [{"name": name, "status": "completed", "conclusion": "success",
                 "steps": [{"name": step, "status": "completed", "conclusion": "success"} for step in (steps if name == "Model smoke" else (*steps, "Record physical performance identity", "Upload physical performance identity"))]}
                for name, steps in p.PHYSICAL_STEPS.values()]
        p.check_jobs(jobs)
        for job in jobs:
            if job["steps"]:
                job["steps"][0]["conclusion"] = "skipped"
                with self.assertRaises(p.NotIdentical):
                    p.check_jobs(jobs)
                job["steps"][0]["conclusion"] = "success"


    def test_exact_accepted_merge_tree_and_trust_source(self):
        # Actual Git ancestry and changes, not a mocked diff shape.
        old_cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            os.chdir(directory)
            try:
                def git(*args):
                    return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL, text=True).strip()
                git("init", "-b", "main")
                git("config", "user.name", "Test")
                git("config", "user.email", "test@example.invalid")
                for name, value in {p.SELF: "trusted policy", p.WORKFLOW: "name: CI\njobs:\n  hack:\n    run: old\n  bench:\n    run: actual\n",
                                    "scripts/feature_powerset.py": "before", "Cargo.lock": "original"}.items():
                    path = Path(name)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(value)
                git("add", ".")
                git("commit", "-m", "initial")
                previous = git("rev-parse", "HEAD")
                git("switch", "-c", "measured")
                Path("Cargo.lock").write_text("accepted")
                git("commit", "-am", "physical candidate")
                measured = git("rev-parse", "HEAD")
                git("switch", "main")
                git("merge", "--no-ff", "measured", "-m", "accepted")
                base = git("rev-parse", "HEAD")
                git("switch", "-c", "candidate")
                Path("scripts/feature_powerset.py").write_text("after")
                git("commit", "-am", "alias change")
                head = git("rev-parse", "HEAD")
                self.assertEqual(p.source_identity(base, head), (measured, previous))
                Path(p.SELF).write_text("changed trust")
                git("commit", "-am", "policy change")
                with self.assertRaises(p.NotIdentical):
                    p.source_identity(base, git("rev-parse", "HEAD"))
            finally:
                os.chdir(old_cwd)

    def test_identity_conditionals_confined_to_performance_jobs(self):
        workflow = (Path(__file__).resolve().parents[1] / p.WORKFLOW).read_text()
        jobs = re.split(r"(?m)^  ([a-z0-9-]+):\n", workflow)[1:]
        sections = dict(zip(jobs[::2], jobs[1::2]))
        self.assertEqual({name for name, block in sections.items()
                          if "steps.identity.outputs" in block},
                         {"bench", "asr-performance", "speaker-performance"})
        coverage = sections["coverage-e2e"]
        self.assertIn("if: inputs.full", coverage)
        self.assertIn("actions/checkout@v7", coverage)
        self.assertIn("dtolnay/rust-toolchain@stable", coverage)
        self.assertIn("Swatinem/rust-cache@v2", coverage)
        self.assertIn("actions/cache@v6", coverage)
        self.assertNotIn("performance_identity", coverage)

    def test_root_only_absent_cpu_max(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            leaf = root / "system.slice/service"
            leaf.mkdir(parents=True)
            (leaf / "cpu.max").write_text("max 100000\n")
            (leaf.parent / "cpu.max").write_text("400000 100000\n")
            self.assertEqual(p.cgroup_quota_chain(leaf, root),
                             ["max 100000", "400000 100000", "root-unlimited"])
            (leaf.parent / "cpu.max").unlink()
            with self.assertRaises(p.NotIdentical):
                p.cgroup_quota_chain(leaf, root)
            (leaf.parent / "cpu.max").write_text("invalid 100000")
            with self.assertRaises(p.NotIdentical):
                p.cgroup_quota_chain(leaf, root)

    def test_cpu_root_must_be_verified_cgroup2_mount(self):
        mount = "123 12 0:42 / /sys/fs/cgroup rw - cgroup2 cgroup rw\n"
        cgroup = "0::/system.slice/service\n"
        for content in (mount.replace("cgroup2", "cgroup"),
                        mount.replace("0:42 / /sys/fs", "0:42 /container /sys/fs"),
                        mount + mount.replace("/sys/fs/cgroup ", "/sys/fs/cgroup/system.slice ")):
            with patch.object(Path, "read_text", return_value=content), \
                 patch.object(p, "cgroup_quota_chain") as inspect:
                with self.assertRaises(p.NotIdentical):
                    p.visible_cpu_quota()
                inspect.assert_not_called()
        with patch.object(Path, "read_text", side_effect=[mount, cgroup]), \
             patch.object(p, "cgroup_quota_chain", return_value=["root-unlimited"]) as inspect:
            self.assertEqual(p.visible_cpu_quota(), ["root-unlimited"])
            inspect.assert_called_once_with(Path("/sys/fs/cgroup/system.slice/service"),
                                            Path("/sys/fs/cgroup"))

    def test_stage_error_does_not_include_source_path(self):
        with self.assertRaisesRegex(p.NotIdentical, r"^native input unavailable \(FileNotFoundError\)$"):
            with p.stage("native input"):
                raise FileNotFoundError("private/source/path")

    def test_cache_action_identity_requires_exact_extracted_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = root / "repo/repo"
            workspace.mkdir(parents=True)
            runner_temp = root / "_temp"
            runner_temp.mkdir()
            source = root / "_actions/Swatinem/rust-cache/v2"
            source.mkdir(parents=True)
            (source / "action.yml").write_text("runs: reviewed")
            (source / "dist").mkdir()
            program = source / "dist/main.js"
            program.write_text("first")
            env = {"GITHUB_WORKSPACE": str(workspace), "RUNNER_TEMP": str(runner_temp)}
            with patch.dict(os.environ, env):
                initial = p.cache_action_identity()
                program.write_text("second")
                self.assertNotEqual(initial, p.cache_action_identity())
                program.unlink()
                program.symlink_to(source / "action.yml")
                with self.assertRaises(p.NotIdentical):
                    p.cache_action_identity()
                program.unlink()
                (source / "action.yml").unlink()
                with self.assertRaises(p.NotIdentical):
                    p.cache_action_identity()

    def test_link_receipts_must_attest_exact_native_path(self):
        path = Path("/checked/cache/libonnxruntime.a")
        row = {"reason": "build-script-executed",
               "package_id": "registry+https://github.com/rust-lang/crates.io-index#ort-sys@2.0.0-rc.15",
               "linked_paths": ["native=/checked/cache"], "linked_libs": ["stdc++", "static=onnxruntime"]}
        with patch.object(Path, "read_text", return_value=__import__("json").dumps(row)):
            p.verify_physical_links("speaker", path)
        with patch.object(Path, "read_text", return_value=__import__("json").dumps({**row, "linked_paths": ["native=/other"]})):
            with self.assertRaises(p.NotIdentical):
                p.verify_physical_links("speaker", path)

    def test_force_physical_does_not_read_previous_receipt(self):
        with patch.object(p, "api") as api:
            with self.assertRaises(p.NotIdentical):
                p.check("bench", "a"*40, True)
        api.assert_not_called()

    def test_artifact_digest_identity_and_member_bound(self):
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as zipped:
            zipped.writestr("bench.json", '{"schema":1}')
        data = archive.getvalue()
        row = {"id": 6, "name": "performance-identity-bench-1", "expired": False,
               "size_in_bytes": len(data), "digest": "sha256:" + p.digest(data)}
        run = {"id": 5, "run_attempt": 1}

        def read(record):
            with patch.object(p, "api", return_value={"total_count": 1, "artifacts": [record]}), \
                 patch.object(p, "command", return_value=data):
                return p.load_receipt("owner/repo", run, "bench")

        self.assertEqual(read(row), {"schema": 1})
        for changed in [{"digest": "sha256:" + "0"*64}, {"expired": True},
                        {"name": "performance-identity-bench-2"}, {"size_in_bytes": p.MAX_RECEIPT}]:
            with self.subTest(changed=changed), self.assertRaises(p.NotIdentical):
                read({**row, **changed})

    def test_mismatched_accepted_receipt_requires_physical(self):
        env = {"GITHUB_REPOSITORY": "owner/repo", "GITHUB_SHA": "c"*40}
        run = {"id": 1, "run_attempt": 1}
        with patch.dict(os.environ, env), patch.object(p, "api", return_value={"commit": {"sha": "a"*40}}), \
             patch.object(p, "source_identity", return_value=("b"*40, "d"*40)), \
             patch.object(p, "find_run", return_value=run), patch.object(p, "load_receipt", return_value={"different": True}), \
             patch.object(p, "software_identity", return_value={}), patch.object(p, "receipt", return_value={"expected": True}):
            with self.assertRaises(p.NotIdentical):
                p.check("bench", "a"*40, False)


if __name__ == "__main__":
    unittest.main()
