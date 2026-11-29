"""Exercise notice staging through the CLI archive and offline installer."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import textwrap
import tomllib
import unittest

ROOT = Path(__file__).resolve().parents[1]
NOTICES = Path("notices/opura-0.2.14")
DIGESTS = {
    "LICENSE": "36a17a657e71cac2a86e46bea3957b3a3fac4ada2e3c918de4d2253b2b52db12",
    "THIRD_PARTY_NOTICES.md": "7e382e1c7dcc128a693f4b5fb9d82b93828864f05d29fb5db548b5edb2457e57",
}


def archive_step(name="Package tarball"):
    workflow = (ROOT / ".github/workflows/release.yml").read_text()
    step = workflow.split(f"      - name: {name}\n", 1)[1].split("\n      - name:", 1)[0]
    return textwrap.dedent(step.split("        run: |\n", 1)[1])


class ArchiveNotices(unittest.TestCase):
    def setUp(self):
        context = tempfile.TemporaryDirectory()
        self.addCleanup(context.cleanup)
        self.tmp = Path(context.name)
        self.src = self.tmp / "src"
        self.src.mkdir()
        for item in ("Cargo.lock", "LICENSE", "NOTICE", "README.md", "CHANGELOG.md"):
            shutil.copy(ROOT / item, self.src)
        shutil.copytree(ROOT / "packaging", self.src / "packaging")
        (self.src / "scripts").mkdir()
        for script in ("build_offline_bundle.sh", "stage-opura-notices.py"):
            path = ROOT / "scripts" / script
            if path.exists():
                shutil.copy(path, self.src / "scripts")

    def check_notices(self, folder):
        for name, expected in DIGESTS.items():
            self.assertEqual(hashlib.sha256((folder / NOTICES / name).read_bytes()).hexdigest(), expected)

    def package_cli(self, runner):
        target = self.src / "target/test/release"
        target.mkdir(parents=True, exist_ok=True)
        executable = "gigastt.exe" if runner == "Windows" else "gigastt"
        (target / executable).write_bytes(b"fixture executable")
        env = dict(os.environ, TARGET="test", TAG="v0", SUFFIX="test", RUNNER_OS=runner,
                   V4_ENABLED="false", GITHUB_OUTPUT=str(self.tmp / "output"), TMPDIR=str(self.tmp))
        return subprocess.run(["bash", "-eu", "-c", archive_step()], cwd=self.src, env=env,
                              capture_output=True, text=True)

    def test_native_archive(self):
        for runner in ("Linux", "macOS", "Windows"):
            with self.subTest(runner=runner):
                result = self.package_cli(runner)
                self.assertEqual(result.returncode, 0, result.stderr)
                with tarfile.open(self.src / "gigastt-0-test.tar.gz") as archive:
                    for name, expected in DIGESTS.items():
                        data = archive.extractfile("./" + (NOTICES / name).as_posix()).read()
                        self.assertEqual(hashlib.sha256(data).hexdigest(), expected)

    def test_older_source_checkout(self):
        (self.src / "Cargo.lock").write_text("version = 4\n")
        if (self.src / "scripts/stage-opura-notices.py").exists():
            (self.src / "scripts/stage-opura-notices.py").unlink()
        result = self.package_cli("Linux")
        self.assertEqual(result.returncode, 0, result.stderr)
        with tarfile.open(self.src / "gigastt-0-test.tar.gz") as archive:
            self.assertFalse(any("opura" in name for name in archive.getnames()))

    def test_missing_or_corrupt_source(self):
        for name, data in (("LICENSE", b"damaged"), ("THIRD_PARTY_NOTICES.md", None)):
            with self.subTest(name=name):
                source = self.src / "packaging" / NOTICES / name
                original = source.read_bytes()
                if data is None:
                    source.unlink()
                else:
                    source.write_bytes(data)
                result = self.package_cli("Linux")
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse((self.src / "gigastt-0-test.tar.gz").exists())
                source.write_bytes(original)

    def test_changed_opura_package_pin(self):
        lockfile = self.src / "Cargo.lock"
        lockfile.write_text(lockfile.read_text().replace(
            'name = "opura"\nversion = "0.2.14"', 'name = "opura"\nversion = "0.2.15"'))
        result = self.package_cli("Linux")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Opura package pin differs", result.stderr)
        self.assertFalse((self.src / "gigastt-0-test.tar.gz").exists())

    def package_ffi(self):
        target = self.src / "target/test/release"
        target.mkdir(parents=True, exist_ok=True)
        include = self.src / "crates/gigastt-ffi/include"
        include.mkdir(parents=True, exist_ok=True)
        for path in (target / "libgigastt_ffi.so", target / "libgigastt_ffi.a", include / "gigastt.h"):
            path.write_bytes(path.name.encode())
        env = dict(os.environ, TARGET="test", TAG="v0", SUFFIX="test",
                   GITHUB_OUTPUT=str(self.tmp / "output"), TMPDIR=str(self.tmp))
        return subprocess.run(["bash", "-eu", "-c", archive_step("Package FFI tarball")],
                              cwd=self.src, env=env, capture_output=True, text=True)

    def test_ffi_archive(self):
        result = self.package_ffi()
        self.assertEqual(result.returncode, 0, result.stderr)
        with tarfile.open(self.src / "gigastt-ffi-0-test.tar.gz") as archive:
            for name, expected in DIGESTS.items():
                data = archive.extractfile("./" + (NOTICES / name).as_posix()).read()
                self.assertEqual(hashlib.sha256(data).hexdigest(), expected)
            for name in ("lib/libgigastt_ffi.so", "lib/libgigastt_ffi.a", "include/gigastt.h"):
                self.assertEqual(archive.extractfile("./" + name).read(), Path(name).name.encode())

    def test_ffi_older_source_checkout(self):
        (self.src / "Cargo.lock").write_text("version = 4\n")
        (self.src / "scripts/stage-opura-notices.py").unlink()
        result = self.package_ffi()
        self.assertEqual(result.returncode, 0, result.stderr)
        with tarfile.open(self.src / "gigastt-ffi-0-test.tar.gz") as archive:
            self.assertFalse(any("opura" in name for name in archive.getnames()))

    def test_ffi_missing_or_corrupt_source(self):
        for name, data in (("LICENSE", b"damaged"), ("THIRD_PARTY_NOTICES.md", None)):
            with self.subTest(name=name):
                source = self.src / "packaging" / NOTICES / name
                original = source.read_bytes()
                if data is None:
                    source.unlink()
                else:
                    source.write_bytes(data)
                result = self.package_ffi()
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse((self.src / "gigastt-ffi-0-test.tar.gz").exists())
                source.write_bytes(original)

    def test_ffi_changed_opura_package_pin(self):
        lockfile = self.src / "Cargo.lock"
        lockfile.write_text(lockfile.read_text().replace(
            'name = "opura"\nversion = "0.2.14"', 'name = "opura"\nversion = "0.2.15"'))
        result = self.package_ffi()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Opura package pin differs", result.stderr)
        self.assertFalse((self.src / "gigastt-ffi-0-test.tar.gz").exists())

    def deb_preflight(self):
        # Execute the actual workflow until cargo-deb would run. The native
        # archive is separately exercised with the release cargo-deb version.
        step = archive_step("Build deb packages").split("cargo deb --no-build", 1)[0]
        env = dict(os.environ, TARGET="test", TAG="v0", TMPDIR=str(self.tmp))
        return subprocess.run(["bash", "-eu", "-c", step], cwd=self.src, env=env,
                              capture_output=True, text=True)

    def test_deb_notice_assets(self):
        manifest = ROOT / "crates/gigastt/Cargo.toml"
        assets = tomllib.loads(manifest.read_text())["package"]["metadata"]["deb"]["assets"]
        for name, digest in DIGESTS.items():
            with self.subTest(name=name):
                relative = (NOTICES / name).as_posix()
                target = "usr/share/doc/gigastt/" + relative
                matches = [asset for asset in assets if asset[1] == target]
                self.assertEqual(matches, [["../../packaging/" + relative, target, "644"]])
                data = (manifest.parent / matches[0][0]).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), digest)

    def test_deb_preflight(self):
        result = self.deb_preflight()
        self.assertEqual(result.returncode, 0, result.stderr)
        for name, data in (("LICENSE", b"damaged"), ("THIRD_PARTY_NOTICES.md", None)):
            with self.subTest(name=name):
                source = self.src / "packaging" / NOTICES / name
                original = source.read_bytes()
                if data is None:
                    source.unlink()
                else:
                    source.write_bytes(data)
                self.assertNotEqual(self.deb_preflight().returncode, 0)
                source.write_bytes(original)
        lock = self.src / "Cargo.lock"
        lock.write_text(lock.read_text().replace(
            'name = "opura"\nversion = "0.2.14"', 'name = "opura"\nversion = "0.2.15"'))
        result = self.deb_preflight()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Opura package pin differs", result.stderr)
        lock.write_text("version = 4\n")
        (self.src / "scripts/stage-opura-notices.py").unlink()
        result = self.deb_preflight()
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_offline_bundle_and_installer(self):
        models = self.tmp / "models"
        (models / "punct").mkdir(parents=True)
        for name in ("v3_rnnt_encoder_int8.onnx", "v3_rnnt_decoder.onnx", "v3_rnnt_joint.onnx",
                     "v3_vocab.txt", "punct/rupunct_small_int8.onnx", "punct/tokenizer.json", "punct/config.json"):
            (models / name).write_bytes(b"fixture")
        command = ["bash", self.src / "scripts/build_offline_bundle.sh", "--version", "0",
                   "--suffix", "test", "--binary", self.src / "LICENSE", "--models", models,
                   "--output", self.tmp]
        subprocess.run(command, check=True, capture_output=True)
        root = self.tmp / "unpacked"
        with tarfile.open(self.tmp / "gigastt-0-offline-test.tar.gz") as archive:
            archive.extractall(root, filter="data")
        self.check_notices(root)
        tools = self.tmp / "tools"
        tools.mkdir()
        identity = tools / "id"
        identity.write_text("#!/bin/sh\n[ \"$1\" = -u ] && echo 0\n")
        identity.chmod(0o755)
        env = dict(os.environ, PATH=str(tools) + os.pathsep + os.environ["PATH"])
        prefix = self.tmp / "prefix"
        install = ["bash", root / "install.sh", "--no-systemd", "--prefix", prefix,
                   "--model-root", self.tmp / "installed-models"]
        for name, data in (("LICENSE", b"damaged"), ("THIRD_PARTY_NOTICES.md", None)):
            path = root / NOTICES / name
            original = path.read_bytes()
            if data is None:
                path.unlink()
            else:
                path.write_bytes(data)
            self.assertNotEqual(subprocess.run(install, env=env, capture_output=True).returncode, 0)
            self.assertFalse(prefix.exists())
            path.write_bytes(original)
        result = subprocess.run(install, env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.check_notices(prefix / "share/doc/gigastt")


if __name__ == "__main__":
    unittest.main()
