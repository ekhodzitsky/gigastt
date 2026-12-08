"""Regression tests for the semantic alias coverage proof."""
import os
import unittest
from unittest.mock import patch
import subprocess
from pathlib import Path

import feature_powerset as proof


class CoverageTests(unittest.TestCase):
    def setUp(self):
        self.features = {"default": ["file-decode"], "a": ["dep:a"],
                         "file-decode": ["dep:unlace"], "unlace": ["file-decode"],
                         "extended-aac": ["file-decode"], "legacy-webm-opus": ["file-decode"]}

    def test_alias_is_only_a_label(self):
        self.assertEqual(proof.closure(self.features, {"unlace"}, True),
                         proof.closure(self.features, {"file-decode"}, True))
        self.assertNotEqual(proof.closure(self.features, {"legacy-webm-opus"}, True),
                            proof.closure(self.features, {"file-decode"}, True))

    def test_dependency_is_not_alias(self):
        self.assertIn("dep:unlace", proof.closure(self.features, {"unlace"}, True))

    def test_default_marker_not_removed(self):
        self.assertNotEqual(proof.closure(self.features, {"default"}, True),
                            proof.closure(self.features, {"file-decode"}, True))

    def test_missing_coverage_fails(self):
        with self.assertRaises(proof.ProofError):
            proof.compare_coverage({("core", frozenset({"a"}))}, set())

    def test_unexpected_command_fails(self):
        for text in ["cargo check --locked", "cargo check --locked --manifest-path ../Cargo.toml --no-default-features",
                     "cargo check --locked --manifest-path crates/x/Cargo.toml --no-default-features --features a --release"]:
            with self.subTest(text=text), self.assertRaises(proof.ProofError):
                proof.parse_command(text, {Path("crates/x/Cargo.toml")})

    def test_source_alias_observation_fails(self):
        for source in [b'cfg!(feature = "unlace")', b'cfg(feature = r#"extended-aac"#)',
                       b'env!("CARGO_FEATURE_EXTENDED_AAC")', b'std::env::vars_os()', b'e::vars()', b'include!("alias.inc")', b'#[path="alias.inc"] mod foo;']:
            with self.subTest(source=source), self.assertRaises(proof.ProofError):
                proof.check_source("src/lib.rs", source)

    def test_tree_ignores_forced_color_without_losing_duplicate_marker(self):
        package = f"1gigastt-core v2.24.0 ({Path.cwd() / proof.CORE.parent})"

        def fake_output(command):
            # Cargo marks repeated subtrees in ANSI color if the environment
            # forces it. Request plain output, rather than weakening equality.
            colored = " (*)" if "--color" in command and command[command.index("--color") + 1] == "never" else " \x1b[33m\x1b[2m(*)\x1b[39m\x1b[22m"
            labels = "file-decode,unlace" if "--features" in command else "file-decode"
            return f"{package}|{labels}{colored}\n"

        with patch.dict(os.environ, {"CARGO_TERM_COLOR": "always"}), patch.object(proof, "output", side_effect=fake_output):
            alias = proof.tree(proof.SERVER, "unlace")
            canonical = proof.tree(proof.SERVER, "")
        self.assertEqual(alias, canonical)
        self.assertEqual(alias, [(package, ("file-decode",), True)])

    def test_failed_proof_runs_full_matrix_only(self):
        with patch.object(proof, "prove", side_effect=proof.ProofError("changed")),              patch.object(proof.subprocess, "run") as run:
            proof.main()
        run.assert_called_once_with(proof.ORIGINAL, check=True)

    def test_compile_failure_propagates(self):
        with patch.object(proof, "prove"),              patch.object(proof.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "cargo")) as run:
            with self.assertRaises(subprocess.CalledProcessError):
                proof.main()
        self.assertEqual(run.call_count, 1)


if __name__ == "__main__":
    unittest.main()
