"""Model-free controls for the conservative performance identity lane."""
import io
import os
import re
import zipfile
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import ANY, patch

import performance_identity as p


class IdentityTests(unittest.TestCase):
    def test_only_reviewed_modified_paths(self):
        p.check_paths([("M", "scripts/feature_powerset.py"), ("M", "docs/performance-regressions.md")])
        for item in [("A", "scripts/feature_powerset.py"), ("D", "docs/performance-regressions.md"),
                     ("M", "Cargo.lock"), ("M", "crates/gigastt-core/build.rs"),
                     ("M", "docs/examples/model.toml"), ("M", "scripts/performance_identity.py")]:
            with self.subTest(item=item), self.assertRaises(p.NotIdentical):
                p.check_paths([item])

    def test_performance_role_caches_exclude_revision_targets(self):
        workflow = (Path(__file__).resolve().parents[1] / p.WORKFLOW).read_text()
        sections = re.split(r"(?m)^  ([a-z0-9-]+):\n", workflow)[1:]
        jobs = dict(zip(sections[::2], sections[1::2], strict=True))
        pattern = r"(?m)^      - uses: Swatinem/rust-cache@v2\n        with:\n((?:          [^\n]+\n)+)"
        for role in ("speaker-performance", "asr-performance"):
            with self.subTest(role=role):
                cache, = re.findall(pattern, jobs[role])
                self.assertEqual(cache.splitlines(), [
                    f"          shared-key: {role}-sources-v1",
                    "          cache-targets: false",
                    "          save-if: ${{ github.ref == 'refs/heads/main' }}",
                ])
        # The ordinary Criterion cache is shared with other compile jobs and
        # is intentionally unchanged by this narrowly scoped policy.
        cache, = re.findall(pattern, jobs["bench"])
        self.assertEqual(cache.splitlines(), [
            "          shared-key: ci",
            "          save-if: ${{ github.ref == 'refs/heads/main' }}",
        ])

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

    def physical_jobs(self):
        jobs = []
        for role, (name, steps) in p.PHYSICAL_STEPS.items():
            enrolled = steps if role == "smoke" else (
                *steps, "Check accepted physical performance identity",
                "Record physical performance identity", "Upload physical performance identity")
            jobs.append({"name": name, "status": "completed", "conclusion": "success",
                         "steps": [{"name": step, "status": "completed", "conclusion": "success"}
                                   for step in enrolled]})
        return jobs

    def test_physical_jobs_not_inherited(self):
        jobs = self.physical_jobs()
        for role in ("bench", "speaker", "asr"):
            self.assertTrue(p.check_jobs(jobs, role))
        bench = jobs[0]
        for step in bench["steps"]:
            if step["name"] != "Check accepted physical performance identity":
                step["conclusion"] = "skipped"
        # The accepted run contains an inherited benchmark but still provides
        # independently verified physical speaker/ASR witnesses.
        self.assertFalse(p.check_jobs(jobs, "bench"))
        self.assertTrue(p.check_jobs(jobs, "speaker"))
        self.assertTrue(p.check_jobs(jobs, "asr"))
        bench["steps"][0]["conclusion"] = "success"
        with self.assertRaises(p.NotIdentical):
            p.check_jobs(jobs, "speaker")

    def test_failed_or_duplicate_physical_step_requires_full(self):
        for role in ("bench", "speaker", "asr", "smoke"):
            jobs = self.physical_jobs()
            job = next(job for job in jobs if job["name"] == p.PHYSICAL_STEPS[role][0])
            job["steps"][0]["conclusion"] = "failure"
            with self.assertRaises(p.NotIdentical):
                p.check_jobs(jobs, "bench")
            job["steps"][0]["conclusion"] = "success"
            job["steps"].append(job["steps"][0])
            with self.assertRaises(p.NotIdentical):
                p.check_jobs(jobs, "bench")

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
                                    "scripts/feature_powerset.py": "before", "docs/performance-regressions.md": "old", "Cargo.lock": "original"}.items():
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
                git("switch", "main")
                git("merge", "--no-ff", "candidate", "-m", "accepted docs")
                accepted_docs = git("rev-parse", "HEAD")
                git("switch", "-c", "followup")
                Path("scripts/feature_powerset.py").write_text("next")
                git("commit", "-am", "followup alias change")
                followup = git("rev-parse", "HEAD")
                self.assertEqual(list(p.accepted_anchors(accepted_docs, followup)),
                                 [(head, base), (measured, previous)])
                # Temporary changes to the protected policy may not disappear
                # from the proof just because the net tree delta is harmless.
                Path(p.SELF).write_text("temporary change")
                git("commit", "-am", "changed trust")
                Path(p.SELF).write_text("trusted policy")
                git("commit", "-am", "restored trust")
                with self.assertRaises(p.NotIdentical):
                    list(p.accepted_anchors(accepted_docs, git("rev-parse", "HEAD")))
                # An accepted revision reached through a second parent is
                # not on the candidate's reviewed first-parent history.
                git("switch", "-c", "outside", base)
                Path("docs/performance-regressions.md").write_text("unrelated")
                git("commit", "-am", "outside docs")
                git("merge", "--no-ff", accepted_docs, "-m", "second-parent baseline")
                with self.assertRaises(p.NotIdentical):
                    p.source_identity(accepted_docs, git("rev-parse", "HEAD"))

                # Even with the accepted base on first-parent ancestry,
                # a side branch can conceal reverted disallowed changes.
                git("switch", "-c", "side", accepted_docs)
                Path("Cargo.lock").write_text("temporary lock")
                git("commit", "-am", "side lock")
                Path("Cargo.lock").write_text("accepted")
                git("commit", "-am", "restored side lock")
                Path("docs/performance-regressions.md").write_text("side docs")
                git("commit", "-am", "side docs")
                git("switch", "-c", "merge-candidate", accepted_docs)
                git("merge", "--no-ff", "side", "-m", "hidden side history")
                with self.assertRaises(p.NotIdentical):
                    p.source_identity(accepted_docs, git("rev-parse", "HEAD"))

                # An intervening accepted nonallowed change and its revert
                # may not disappear from an ancestor-to-candidate proof.
                git("switch", "main")
                git("switch", "-c", "lock-change")
                Path("Cargo.lock").write_text("different")
                git("commit", "-am", "changed lock")
                git("switch", "main")
                git("merge", "--no-ff", "lock-change", "-m", "accepted changed lock")
                changed_lock = git("rev-parse", "HEAD")
                git("switch", "-c", "lock-revert")
                Path("Cargo.lock").write_text("accepted")
                git("commit", "-am", "reverted lock")
                reverted = git("rev-parse", "HEAD")
                git("switch", "main")
                git("merge", "--no-ff", "lock-revert", "-m", "accepted revert")
                reverted_base = git("rev-parse", "HEAD")
                git("switch", "-c", "after-revert")
                Path("docs/performance-regressions.md").write_text("allowed")
                git("commit", "-am", "docs")
                self.assertEqual(list(p.accepted_anchors(reverted_base, git("rev-parse", "HEAD"))),
                                 [(reverted, changed_lock)])

                git("switch", "candidate")
                Path(p.SELF).write_text("changed trust")
                git("commit", "-am", "policy change")
                with self.assertRaises(p.NotIdentical):
                    p.source_identity(base, git("rev-parse", "HEAD"))
            finally:
                os.chdir(old_cwd)

    def test_anchor_inventory_is_bounded(self):
        with patch.object(p, "source_identity", return_value=("m", "p")), \
             patch.object(p, "check_transition") as transition, \
             patch.object(p, "check_linear_chain") as linear, \
             patch.object(p, "accepted_merge", return_value=("m", "p")) as merge:
            self.assertEqual(len(list(p.accepted_anchors("base", "head"))), p.MAX_ACCEPTED_ANCHORS)
            self.assertEqual(transition.call_count, p.MAX_ACCEPTED_ANCHORS - 1)
            self.assertEqual(linear.call_count, p.MAX_ACCEPTED_ANCHORS - 1)
            self.assertEqual(merge.call_count, p.MAX_ACCEPTED_ANCHORS - 1)

    def test_search_api_timeout_is_bounded(self):
        with patch.object(p.time, "monotonic", return_value=100):
            self.assertEqual(p.search_timeout(200), 45)
            self.assertEqual(p.search_timeout(101), 1)
            with self.assertRaises(p.NotIdentical):
                p.search_timeout(100)

    def test_latest_failed_or_ambiguous_run_never_falls_back(self):
        workflow = {"path": p.WORKFLOW, "state": "active", "id": 9}
        rows = [{"id": 1, "created_at": "2026-01-01T00:00:00Z"},
                {"id": 2, "created_at": "2026-01-02T00:00:00Z"}]
        run = {"id": 2, "workflow_id": 9, "path": p.WORKFLOW, "event": "workflow_dispatch",
               "status": "completed", "conclusion": "failure", "run_attempt": 1,
               "head_sha": "a"*40, "repository": {"full_name": "owner/repo"},
               "head_repository": {"full_name": "owner/repo"}}
        with patch.object(p, "api", side_effect=[workflow, {"total_count": 2, "workflow_runs": rows}, run]) as api:
            with self.assertRaises(p.NotIdentical):
                p.find_run("owner/repo", "a"*40, "bench")
            self.assertEqual(api.call_count, 3)
        rows[1]["created_at"] = rows[0]["created_at"]
        with patch.object(p, "api", side_effect=[workflow, {"total_count": 2, "workflow_runs": rows}]) as api:
            with self.assertRaises(p.NotIdentical):
                p.find_run("owner/repo", "a"*40, "bench")
            self.assertEqual(api.call_count, 2)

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

    def test_bounded_search_never_loads_skipped_role_receipts(self):
        env = {"GITHUB_REPOSITORY": "owner/repo", "GITHUB_SHA": "c"*40}
        skipped = {"id": 1, "run_attempt": 1}
        measured = {"id": 2, "run_attempt": 1}
        software = {"cpu": "same"}
        with patch.dict(os.environ, env), \
             patch.object(p, "api", return_value={"commit": {"sha": "a"*40}}), \
             patch.object(p, "accepted_anchors", return_value=iter([("b"*40, "d"*40), ("e"*40, "f"*40)])), \
             patch.object(p, "find_run", side_effect=[(skipped, False), (measured, True)]), \
             patch.object(p, "load_receipt", return_value={"software": software, "head": "e"*40}) as read, \
             patch.object(p, "software_identity", return_value=software) as identity, \
             patch.object(p, "receipt", return_value={"software": software, "head": "e"*40}):
            p.check("bench", "a"*40, False)
        read.assert_called_once_with("owner/repo", measured, "bench", ANY)
        identity.assert_called_once_with("bench", False)

    def test_mismatched_accepted_receipt_requires_physical(self):
        env = {"GITHUB_REPOSITORY": "owner/repo", "GITHUB_SHA": "c"*40}
        run = {"id": 1, "run_attempt": 1}
        with patch.dict(os.environ, env), patch.object(p, "api", return_value={"commit": {"sha": "a"*40}}), \
             patch.object(p, "accepted_anchors", return_value=iter([("b"*40, "d"*40)])), \
             patch.object(p, "find_run", return_value=(run, True)), \
             patch.object(p, "load_receipt", return_value={"software": {"cpu": "different"}}), \
             patch.object(p, "software_identity", return_value={"cpu": "same"}), \
             patch.object(p, "receipt", return_value={"software": {"cpu": "same"}}):
            with self.assertRaises(p.NotIdentical):
                p.check("bench", "a"*40, False)

    def test_software_mismatch_may_find_an_older_exact_physical_role(self):
        env = {"GITHUB_REPOSITORY": "owner/repo", "GITHUB_SHA": "c"*40}
        run1 = {"id": 1, "run_attempt": 1}
        run2 = {"id": 2, "run_attempt": 1}
        with patch.dict(os.environ, env), patch.object(p, "api", return_value={"commit": {"sha": "a"*40}}), \
             patch.object(p, "accepted_anchors", return_value=iter([("b"*40, "d"*40), ("e"*40, "f"*40)])), \
             patch.object(p, "find_run", side_effect=[(run1, True), (run2, True)]), \
             patch.object(p, "load_receipt", side_effect=[{"software": {"cpu": "other"}}, {"software": {"cpu": "same"}}]), \
             patch.object(p, "software_identity", return_value={"cpu": "same"}) as identity, \
             patch.object(p, "receipt", return_value={"software": {"cpu": "same"}}):
            p.check("asr", "a"*40, False)
        identity.assert_called_once_with("asr", False)

    def test_non_cpu_input_mismatch_never_tries_older_role(self):
        env = {"GITHUB_REPOSITORY": "owner/repo", "GITHUB_SHA": "c"*40}
        software = {"cpu": "a"*64, "native_ort": "b"*64, "models": {"speaker": "c"*64},
                    "tools": [["d"*64, "e"*64]], "packages": "f"*64}
        run = {"id": 1, "run_attempt": 1}
        for field, value in (("native_ort", "0"*64), ("models", {"speaker": "0"*64}),
                             ("tools", [["0"*64, "e"*64]]), ("packages", "0"*64),
                             ("cpu", "malformed")):
            with self.subTest(field=field), patch.dict(os.environ, env), \
                 patch.object(p, "api", return_value={"commit": {"sha": "a"*40}}), \
                 patch.object(p, "accepted_anchors", return_value=iter([("b"*40, "d"*40), ("e"*40, "f"*40)])), \
                 patch.object(p, "find_run", return_value=(run, True)) as find, \
                 patch.object(p, "load_receipt", return_value={"software": {**software, field: value}}), \
                 patch.object(p, "software_identity", return_value=software), \
                 patch.object(p, "receipt", return_value={"software": software}):
                with self.assertRaises(p.NotIdentical):
                    p.check("speaker", "a"*40, False)
                find.assert_called_once()

    def test_missing_expired_or_unavailable_evidence_stops_search(self):
        env = {"GITHUB_REPOSITORY": "owner/repo", "GITHUB_SHA": "c"*40}
        run = {"id": 1, "run_attempt": 1}
        for missing in ("receipt unavailable", "receipt archive integrity or size differs"):
            with self.subTest(missing=missing), patch.dict(os.environ, env), \
                 patch.object(p, "api", return_value={"commit": {"sha": "a"*40}}), \
                 patch.object(p, "accepted_anchors", return_value=iter([("b"*40, "d"*40), ("e"*40, "f"*40)])), \
                 patch.object(p, "find_run", return_value=(run, True)) as find, \
                 patch.object(p, "load_receipt", side_effect=p.NotIdentical(missing)), \
                 patch.object(p, "software_identity") as identity:
                with self.assertRaises(p.NotIdentical):
                    p.check("asr", "a"*40, False)
                find.assert_called_once()
                identity.assert_not_called()

    def test_uncertain_receipt_never_tries_older_role(self):
        env = {"GITHUB_REPOSITORY": "owner/repo", "GITHUB_SHA": "c"*40}
        run = {"id": 1, "run_attempt": 1}
        for old in ({"software": {"cpu": "same"}, "head": "wrong"},
                    {"software": {"cpu": []}, "head": "b"*40}):
            with patch.dict(os.environ, env), patch.object(p, "api", return_value={"commit": {"sha": "a"*40}}), \
                 patch.object(p, "accepted_anchors", return_value=iter([("b"*40, "d"*40), ("e"*40, "f"*40)])), \
                 patch.object(p, "find_run", return_value=(run, True)) as find, \
                 patch.object(p, "load_receipt", return_value=old), \
                 patch.object(p, "software_identity", return_value={"cpu": "same"}), \
                 patch.object(p, "receipt", return_value={"software": {"cpu": "same"}, "head": "b"*40}):
                with self.assertRaises(p.NotIdentical):
                    p.check("bench", "a"*40, False)
                find.assert_called_once()


if __name__ == "__main__":
    unittest.main()
