"""Verify native addon redistribution and npm packing with real tarballs."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import textwrap
import unittest

ROOT = Path(__file__).resolve().parents[1]
NOTICES = Path("notices/opura-0.2.14")
DIGESTS = {
    "LICENSE": "36a17a657e71cac2a86e46bea3957b3a3fac4ada2e3c918de4d2253b2b52db12",
    "THIRD_PARTY_NOTICES.md": "7e382e1c7dcc128a693f4b5fb9d82b93828864f05d29fb5db548b5edb2457e57",
}
SYOM_NOTICES = Path("notices/syom-0.10.3")
SYOM_DIGESTS = {
    "LICENSE": "a708941648b86e87f6952dd0c3c95d68cfdb3eded139b6e7ac2a3fc822a815c4",
    "NOTICE": "805cbd0fec63300eae0ae840b9b2d901b864582d78365b69579a469c406982aa",
}
UNLACE_NOTICES = Path("notices/unlace-0.2.5")
UNLACE_DIGESTS = {
    "LICENSE": "6fe69a291ac51ce0bd3e3db5bdac713a2546071508a7ee6eb012397c83587f3a",
}
PAYLOAD = {directory / name: digest
           for directory, digests in ((NOTICES, DIGESTS), (SYOM_NOTICES, SYOM_DIGESTS),
                                      (UNLACE_NOTICES, UNLACE_DIGESTS))
           for name, digest in digests.items()}


def stage_step(name):
    workflow = (ROOT / ".github/workflows/node-prebuilds.yml").read_text()
    step = workflow.split(f"      - name: {name}\n", 1)[1].split("\n      - name:", 1)[0]
    return textwrap.dedent(step.split("        run: |\n", 1)[1])


class NodeNotices(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.src = Path(temp.name)
        self.node = self.src / "crates/gigastt-node"
        self.node.mkdir(parents=True)
        for name in ("package.json", "README.md", "loader.js", "install.js", "gigastt.d.ts"):
            shutil.copy(ROOT / "crates/gigastt-node" / name, self.node)
        shutil.copy(ROOT / "Cargo.lock", self.src)
        self.notice = self.src / "packaging" / NOTICES
        shutil.copytree(ROOT / "packaging" / NOTICES, self.notice)
        shutil.copytree(ROOT / "packaging" / SYOM_NOTICES, self.src / "packaging" / SYOM_NOTICES)
        shutil.copytree(ROOT / "packaging" / UNLACE_NOTICES, self.src / "packaging" / UNLACE_NOTICES)
        (self.src / "scripts").mkdir()
        shutil.copy(ROOT / "scripts/stage-opura-notices.py", self.src / "scripts")
        (self.node / "gigastt.test.node").write_bytes(b"native fixture")

    def stage(self, step):
        return subprocess.run(["bash", "-eu", "-c", stage_step(step)], cwd=self.node,
                              capture_output=True, text=True, env=dict(os.environ, RUNNER_OS="Linux", TARGET="test"))

    def check_archive(self, archive, prefix=""):
        for name, expected in PAYLOAD.items():
            member = prefix + name.as_posix()
            self.assertEqual(hashlib.sha256(archive.extractfile(member).read()).hexdigest(), expected)

    def test_actual_npm_pack(self):
        result = self.stage("Stage Opura notices for publication")
        self.assertEqual(result.returncode, 0, result.stderr)
        with tarfile.open(self.node / "opura-notices.tar.gz") as archive:
            self.check_archive(archive)
        result = subprocess.run(["npm", "pack", "--ignore-scripts", "--json"], cwd=self.node,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        packed = json.loads(result.stdout)[0]["filename"]
        with tarfile.open(self.node / packed) as archive:
            self.check_archive(archive, "package/")
            self.assertFalse(any(name.endswith(".node") for name in archive.getnames()))
            self.assertFalse(any(name.endswith("opura-notices.tar.gz") for name in archive.getnames()))

    def test_prebuilt_upload_archive(self):
        result = self.stage("Stage Opura notices for prebuilts")
        self.assertEqual(result.returncode, 0, result.stderr)
        with tarfile.open(self.node / "opura-notices-test.tar.gz") as archive:
            self.check_archive(archive)
        self.assertEqual((self.node / "gigastt.test.node").read_bytes(), b"native fixture")
        workflow = (ROOT / ".github/workflows/node-prebuilds.yml").read_text()
        self.assertIn("crates/gigastt-node/opura-notices.tar.gz", workflow)
        self.assertIn("crates/gigastt-node/opura-notices-${{ matrix.settings.target }}.tar.gz", workflow)

    def test_older_source(self):
        (self.src / "Cargo.lock").write_text("version = 4\n")
        (self.src / "scripts/stage-opura-notices.py").unlink()
        for step in ("Stage Opura notices for prebuilts", "Stage Opura notices for publication"):
            result = self.stage(step)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(list(self.node.glob("opura-notices*.tar.gz")))

    def test_invalid_source_and_pin(self):
        for step in ("Stage Opura notices for prebuilts", "Stage Opura notices for publication"):
            with self.subTest(step=step):
                license_path = self.notice / "LICENSE"
                original = license_path.read_bytes()
                license_path.write_bytes(b"corrupt")
                self.assertNotEqual(self.stage(step).returncode, 0)
                license_path.unlink()
                self.assertNotEqual(self.stage(step).returncode, 0)
                license_path.write_bytes(original)
                lock = self.src / "Cargo.lock"
                original_lock = lock.read_text()
                lock.write_text(original_lock.replace('name = "opura"\nversion = "0.2.14"',
                                                      'name = "opura"\nversion = "0.2.15"'))
                self.assertNotEqual(self.stage(step).returncode, 0)
                lock.write_text(original_lock)
                syom_license = self.src / "packaging" / SYOM_NOTICES / "LICENSE"
                syom_original = syom_license.read_bytes()
                syom_license.write_bytes(b"corrupt")
                self.assertNotEqual(self.stage(step).returncode, 0)
                syom_license.unlink()
                self.assertNotEqual(self.stage(step).returncode, 0)
                syom_license.write_bytes(syom_original)
                lock.write_text(original_lock.replace('name = "syom"\nversion = "0.10.3"',
                                                      'name = "syom"\nversion = "0.10.4"'))
                self.assertNotEqual(self.stage(step).returncode, 0)
                lock.write_text(original_lock)
                unlace_license = self.src / "packaging" / UNLACE_NOTICES / "LICENSE"
                unlace_original = unlace_license.read_bytes()
                unlace_license.write_bytes(b"corrupt")
                self.assertNotEqual(self.stage(step).returncode, 0)
                unlace_license.unlink()
                self.assertNotEqual(self.stage(step).returncode, 0)
                unlace_license.write_bytes(unlace_original)
                lock.write_text(original_lock.replace('name = "unlace"\nversion = "0.2.5"',
                                                      'name = "unlace"\nversion = "0.2.6"'))
                self.assertNotEqual(self.stage(step).returncode, 0)
                lock.write_text(original_lock)
                self.assertFalse(list(self.node.glob("opura-notices*.tar.gz")))


if __name__ == "__main__":
    unittest.main()
