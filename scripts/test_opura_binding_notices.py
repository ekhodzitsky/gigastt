"""Exercise mobile and wheel notice staging and archive verification."""
from pathlib import Path
import hashlib
import os
import shutil
import subprocess
import tempfile
import textwrap
import tomllib
import unittest
import warnings
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NOTICES = Path("notices/opura-0.2.14")
DIGESTS = {
    "LICENSE": "36a17a657e71cac2a86e46bea3957b3a3fac4ada2e3c918de4d2253b2b52db12",
    "THIRD_PARTY_NOTICES.md": "7e382e1c7dcc128a693f4b5fb9d82b93828864f05d29fb5db548b5edb2457e57",
}


def workflow_step(workflow, name):
    text = (ROOT / f".github/workflows/{workflow}.yml").read_text()
    step = text.split(f"      - name: {name}\n", 1)[1].split("\n      - name:", 1)[0]
    return textwrap.dedent(step.split("        run: |\n", 1)[1])


class BindingNotices(unittest.TestCase):
    def setUp(self):
        context = tempfile.TemporaryDirectory()
        self.addCleanup(context.cleanup)
        self.src = Path(context.name)
        self.notice = self.src / "packaging" / NOTICES
        shutil.copytree(ROOT / "packaging" / NOTICES, self.notice)
        shutil.copy(ROOT / "Cargo.lock", self.src)
        for script in ("stage-opura-notices.py", "check-opura-zip-notices.py"):
            (self.src / "scripts").mkdir(exist_ok=True)
            shutil.copy(ROOT / "scripts" / script, self.src / "scripts")
        (self.src / "crates/gigastt-uniffi").mkdir(parents=True)

    def step(self, workflow, name):
        return subprocess.run(["bash", "-eu", "-c", workflow_step(workflow, name)], cwd=self.src,
                              env=dict(os.environ, RUNNER_OS="Linux"), capture_output=True, text=True)

    def fixture_archive(self, target, source, prefix):
        target.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(target, "w") as archive:
            archive.writestr(prefix + "native.fixture", b"native payload")
            for name in DIGESTS:
                archive.write(source / NOTICES / name, prefix + str(NOTICES / name))
        with zipfile.ZipFile(target) as archive:
            self.assertEqual(archive.read(prefix + "native.fixture"), b"native payload")
            for name, expected in DIGESTS.items():
                self.assertEqual(hashlib.sha256(archive.read(prefix + str(NOTICES / name))).hexdigest(), expected)

    def test_android_fixture_aar(self):
        result = self.step("android-aar", "Stage Opura notices for AAR")
        self.assertEqual(result.returncode, 0, result.stderr)
        source = self.src / "packaging/android/gigastt/src/main/assets"
        archive = self.src / "packaging/android/gigastt/build/outputs/aar/gigastt-release.aar"
        self.fixture_archive(archive, source, "assets/")
        result = self.step("android-aar", "Verify AAR Opura notices")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_xcframework_fixture(self):
        result = self.step("ios-xcframework", "Stage Opura notices for xcframework")
        self.assertEqual(result.returncode, 0, result.stderr)
        source = self.src / "GigasttFFI.xcframework"
        archive = self.src / "GigasttFFI.xcframework.zip"
        self.fixture_archive(archive, source, "GigasttFFI.xcframework/")
        result = self.step("ios-xcframework", "Verify xcframework Opura notices")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_wheel_fixture(self):
        with (ROOT / "crates/gigastt-uniffi/pyproject.toml").open("rb") as stream:
            maturin = tomllib.load(stream)["tool"]["maturin"]
        self.assertEqual(maturin["bindings"], "uniffi")
        self.assertIn({"path": "notices/opura-0.2.14/*", "format": "wheel"}, maturin["include"])
        result = self.step("python-wheels", "Stage Opura notices for wheel")
        self.assertEqual(result.returncode, 0, result.stderr)
        source = self.src / "crates/gigastt-uniffi"
        archive = source / "dist/gigastt-2.23.0-py3-none-test.whl"
        self.fixture_archive(archive, source, "")
        result = self.step("python-wheels", "Verify wheel Opura notices")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_old_source_and_invalid_pin(self):
        for workflow, name in (("android-aar", "AAR"), ("ios-xcframework", "xcframework"), ("python-wheels", "wheel")):
            with self.subTest(workflow=workflow):
                lock = self.src / "Cargo.lock"
                original = lock.read_text()
                lock.write_text(original.replace('name = "opura"\nversion = "0.2.14"',
                                                 'name = "opura"\nversion = "0.2.15"'))
                result = self.step(workflow, f"Stage Opura notices for {name}")
                self.assertNotEqual(result.returncode, 0)
                lock.write_text("version = 4\n")
                result = self.step(workflow, f"Stage Opura notices for {name}")
                self.assertEqual(result.returncode, 0, result.stderr)
                result = self.step(workflow, f"Verify {name} Opura notices")
                self.assertEqual(result.returncode, 0, result.stderr)
                lock.write_text(original)

    def test_missing_corrupt_duplicate_archive_notice(self):
        source = self.src / "packaging"
        archive = self.src / "test.zip"
        for mode in ("missing", "corrupt", "duplicate"):
            with self.subTest(mode=mode), zipfile.ZipFile(archive, "w") as pack:
                pack.write(source / NOTICES / "LICENSE", str(NOTICES / "LICENSE"))
                path = str(NOTICES / "THIRD_PARTY_NOTICES.md")
                if mode == "missing":
                    pass
                elif mode == "corrupt":
                    pack.writestr(path, b"wrong bytes")
                else:
                    for _ in range(2):
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", UserWarning)
                            pack.write(source / NOTICES / "THIRD_PARTY_NOTICES.md", path)
                pack.close()
                result = subprocess.run(["python3", "scripts/check-opura-zip-notices.py", str(archive)], cwd=self.src,
                                        capture_output=True)
                self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
