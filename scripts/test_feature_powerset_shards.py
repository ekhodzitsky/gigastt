"""Fail-closed controls for the dynamic native feature matrix partition gate."""
from copy import deepcopy
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import feature_powerset as proof
import feature_powerset_shards as shards

SCOPE = {"repo_id": 7, "head": "a" * 40, "tree": "b" * 40, "run": 10, "attempt": 2}
TOOLCHAIN = {"rustc": "rustc vV", "cargo": "cargo version", "hack": "cargo-hack version",
             "hack_sha256": "c" * 64}
MANIFESTS = {"modules/core/Cargo.toml": "core-new", "app/Cargo.toml": "app-new"}
RAW = [
    "cargo check --locked --manifest-path modules/core/Cargo.toml --no-default-features",
    "cargo check --locked --manifest-path modules/core/Cargo.toml --no-default-features --features a",
    "cargo check --locked --manifest-path modules/core/Cargo.toml --no-default-features --features b",
    "cargo check --locked --manifest-path app/Cargo.toml",
    "cargo check --locked --manifest-path app/Cargo.toml --no-default-features",
    "cargo check --locked --manifest-path app/Cargo.toml --no-default-features --features x",
    "cargo check --locked --manifest-path app/Cargo.toml --no-default-features --features y",
]


def progress_line(i, raw=RAW, names=MANIFESTS):
    argv = raw[i-1].split()
    manifest = argv.pop(4)
    argv.pop(3)
    return f"info: running `{' '.join(argv)}` on {names[manifest]} ({i}/{len(raw)})"


def receipt(partition, mode="reduced"):
    plan = shards.parse_inventory(RAW, MANIFESTS)
    indices = {1: [1, 2, 3], 2: [4, 5, 6], 3: [7]}[partition]
    return {"scope": deepcopy(SCOPE), "partition": partition, "mode": mode,
            "toolchain": deepcopy(TOOLCHAIN), "inventory": shards.inventory_identity(plan),
            "rows": [[i, list(plan[i-1][0])] for i in indices],
            "witnesses": shards.witness_commands() if partition == 1 and mode == "reduced" else []}


class Tests(unittest.TestCase):
    def setUp(self):
        self.plan = shards.parse_inventory(RAW, MANIFESTS)
        self.receipts = {i: receipt(i) for i in shards.PARTITIONS}

    def aggregate(self, matrix="success"):
        return shards.aggregate({i: shards.encode(r) for i, r in self.receipts.items()}, SCOPE, matrix)

    def test_dynamic_inventory_and_progress(self):
        self.assertEqual(len(self.plan), 7)
        lines = [progress_line(1), "info: skipping unrelated", "\x1b[32m"+progress_line(2)+"\x1b[0m"]
        self.assertEqual(shards.progress_rows(lines, self.plan), self.receipts[1]["rows"][:2])
        with self.assertRaises(ValueError):
            shards.parse_inventory(RAW + [RAW[0]], MANIFESTS)

    def test_wrong_manifest_or_tool(self):
        for text in ["cargo check --locked --manifest-path missing/Cargo.toml",
                     "cargo build --locked --manifest-path app/Cargo.toml",
                     "cargo check --manifest-path app/Cargo.toml",
                     "cargo check --locked --manifest-path app/Cargo.toml --manifest-path modules/core/Cargo.toml"]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                shards.parse_inventory([text], MANIFESTS)

    def test_wrong_actual_commands(self):
        for lines in [[progress_line(1), progress_line(1)],
                      [progress_line(2), progress_line(1)],
                      [progress_line(1).replace("core-new", "app-new")],
                      [progress_line(2).replace("--features a", "--features b")],
                      [progress_line(1).replace("/7)", "/8)")], ["only skipped output"]]:
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                shards.progress_rows(lines, self.plan)

    def test_proof_success_uses_reduced_inventory(self):
        with patch.object(proof, "prove", return_value=(["original"], RAW)):
            self.assertEqual(shards.select_inventory(), ("reduced", proof.REDUCED, RAW))

    def test_proof_failure_preserves_full_native_request(self):
        for error in [proof.ProofError("changed"), subprocess.CalledProcessError(1, "cargo"),
                      OSError("input unavailable"), ValueError("invalid input")]:
            with self.subTest(error=error), patch.object(proof, "prove", side_effect=error), \
                 patch.object(proof, "output", return_value="\n".join(RAW)) as output:
                self.assertEqual(shards.select_inventory(), ("original", proof.ORIGINAL, RAW))
                output.assert_called_once_with([*proof.ORIGINAL, "--print-command-list"])

    def test_complete_both_modes_and_witnesses(self):
        self.assertEqual(self.aggregate()["count"], 7)
        self.assertEqual(self.aggregate()["witnesses"], 5)
        self.receipts = {i: receipt(i, "original") for i in shards.PARTITIONS}
        self.assertEqual(self.aggregate()["mode"], "original")
        self.assertEqual(self.aggregate()["witnesses"], 0)

    def test_non_success_or_missing_job(self):
        for outcome in ("failure", "cancelled", "skipped", None, ""):
            with self.subTest(outcome=outcome), self.assertRaises(ValueError):
                self.aggregate(outcome)
        self.receipts.pop(3)
        with self.assertRaises(ValueError):
            self.aggregate()

    def test_mixed_scope_mode_or_toolchain(self):
        mutations = [lambda x: x.update(mode="original"), lambda x: x["scope"].update(attempt=1),
                     lambda x: x["scope"].update(head="d"*40), lambda x: x["scope"].update(tree="d"*40),
                     lambda x: x["toolchain"].update(hack="different"), lambda x: x.update(partition=2),
                     lambda x: x.update(partition=True), lambda x: x["scope"].update(run=11)]
        for mutate in mutations:
            self.receipts[1] = receipt(1)
            mutate(self.receipts[1])
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                self.aggregate()

    def test_reject_incomplete_duplicate_or_tampered_matrix(self):
        mutations = [lambda x: x["rows"].pop(), lambda x: x["rows"].append(x["rows"][0]),
                     lambda x: x["rows"][0].__setitem__(0, 2),
                     lambda x: x["rows"][0][1].append("--release"),
                     lambda x: x["inventory"].update(count=8),
                     lambda x: x["inventory"].update(sha256="f"*64),
                     lambda x: x["witnesses"].pop()]
        for mutate in mutations:
            self.receipts[1] = receipt(1)
            mutate(self.receipts[1])
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                self.aggregate()

    def test_wrong_witness_placement(self):
        self.receipts[2]["witnesses"] = shards.witness_commands()
        with self.assertRaises(ValueError):
            self.aggregate()

    def test_receipt_canonical_and_download_layout(self):
        with self.assertRaises(ValueError):
            shards.decode(b'{"x":1,"x":2}\n')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for partition, row in self.receipts.items():
                path = root / shards.receipt_name(SCOPE, partition)
                path.mkdir()
                (path / "feature-powerset-receipt.json").write_bytes(shards.encode(row))
            self.assertEqual(shards.aggregate_directory(root, SCOPE, "success"), self.aggregate())
            first = root / shards.receipt_name(SCOPE, 1)
            (first / "extra").touch()
            with self.assertRaises(ValueError):
                shards.aggregate_directory(root, SCOPE, "success")
            (first / "extra").unlink()
            (first / "feature-powerset-receipt.json").unlink()
            (first / "feature-powerset-receipt.json").symlink_to(
                root / shards.receipt_name(SCOPE, 2) / "feature-powerset-receipt.json")
            with self.assertRaises(ValueError):
                shards.aggregate_directory(root, SCOPE, "success")

    def test_compiler_failure_is_fatal_no_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipt.json"
            with patch.object(shards, "current_scope", return_value=SCOPE), \
                 patch.object(shards, "toolchain", return_value=TOOLCHAIN), \
                 patch.object(shards, "select_inventory", return_value=("reduced", proof.REDUCED, RAW)), \
                 patch.object(shards, "workspace_manifests", return_value=MANIFESTS), \
                 patch.object(shards.subprocess, "run") as witness, \
                 patch.object(shards, "run_partition", side_effect=subprocess.CalledProcessError(23, "cargo")):
                with self.assertRaises(subprocess.CalledProcessError):
                    shards.run_shard(1, path)
            self.assertFalse(path.exists())
            self.assertEqual(witness.call_count, 5)

    def test_workflow_requires_exact_matrix_and_one_save_writer(self):
        workflow = (Path(__file__).resolve().parents[1] / ".github/workflows/ci.yml").read_text()
        matrix = workflow.split("  hack-shards:\n", 1)[1].split("  hack:\n", 1)[0]
        final = workflow.split("  hack:\n", 1)[1].split("  publish-dry-run:\n", 1)[0]
        self.assertIn("partition: [1, 2, 3]", matrix)
        self.assertIn("fail-fast: false", matrix)
        self.assertIn("shared-key: ci", matrix)
        self.assertEqual(matrix.count("save-if:"), 1)
        self.assertIn("github.ref == 'refs/heads/main' && matrix.partition == 1", matrix)
        self.assertIn("if-no-files-found: error", matrix)
        self.assertNotIn("continue-on-error", matrix)
        self.assertIn("name: Feature Powerset\n", final)
        self.assertIn("needs: hack-shards", final)
        self.assertIn("always()", final)
        self.assertIn("MATRIX_RESULT: ${{ needs.hack-shards.result }}", final)
        self.assertIn('test "$MATRIX_RESULT" = success', final)
        self.assertIn("attempt-${{ github.run_attempt }}-*", final)
        self.assertIn("merge-multiple: false", final)
        self.assertNotIn("continue-on-error", final)

    def test_failed_witness_does_not_run_partition(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipt.json"
            with patch.object(shards, "current_scope", return_value=SCOPE), \
                 patch.object(shards, "toolchain", return_value=TOOLCHAIN), \
                 patch.object(shards, "select_inventory", return_value=("reduced", proof.REDUCED, RAW)), \
                 patch.object(shards, "workspace_manifests", return_value=MANIFESTS), \
                 patch.object(shards.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "cargo")), \
                 patch.object(shards, "run_partition") as run:
                with self.assertRaises(subprocess.CalledProcessError):
                    shards.run_shard(1, path)
                run.assert_not_called()
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
