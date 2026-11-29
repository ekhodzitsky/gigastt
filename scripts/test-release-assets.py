#!/usr/bin/env python3
"""Release upload validation without signing keys or network access."""
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import release_v4_models as combined_verifier

SCRIPT = Path(__file__).with_name('release-assets.py').resolve()


class ReleaseAssetsTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.names = ['app.tar.gz', 'app.tar.gz.sha256', 'app.deb',
                      'SHA256SUMS.txt', 'app.cdx.json']
        for name in self.names:
            (self.root / name).write_text('fixture')

    def run_list(self, signed=False):
        return subprocess.run(['python3', str(SCRIPT), str(self.root),
                               '--signed' if signed else '--unsigned'],
                              text=True, capture_output=True)

    def sign_fixtures(self):
        for name in self.names:
            if not name.endswith('.sha256'):
                (self.root / (name + '.minisig')).write_text('signature fixture')

    def test_unsigned_includes_required_assets_only(self):
        (self.root / 'unrelated.minisig').write_text('stale')
        result = self.run_list()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(set(result.stdout.splitlines()),
                         {str(self.root / name) for name in self.names})

    def test_signed_includes_each_expected_signature(self):
        self.sign_fixtures()
        result = self.run_list(signed=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(set(result.stdout.splitlines()),
                         {str(p) for p in self.root.iterdir()})

    def test_one_missing_signature_fails_without_partial_list(self):
        self.sign_fixtures()
        (self.root / 'app.deb.minisig').unlink()
        result = self.run_list(signed=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, '')

    def test_every_mandatory_category_is_required(self):
        for name in self.names:
            with self.subTest(name=name):
                path = self.root / name
                path.unlink()
                result = self.run_list()
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, '')
                path.write_text('fixture')



class ChecksumNormalizationTests(unittest.TestCase):
    tag = 'v2.23.0'
    names = [
        'gigastt-2.23.0-aarch64-apple-darwin.tar.gz',
        'gigastt-2.23.0-x86_64-unknown-linux-gnu.tar.gz',
        'gigastt-2.23.0-aarch64-unknown-linux-gnu.tar.gz',
        'gigastt-2.23.0-x86_64-pc-windows-msvc.tar.gz',
        'gigastt-ffi-2.23.0-x86_64-unknown-linux-gnu.tar.gz',
        'gigastt-ffi-2.23.0-aarch64-unknown-linux-gnu.tar.gz',
        'gigastt-2.23.0-offline-x86_64-unknown-linux-gnu.tar.gz',
        'gigastt-2.23.0-offline-aarch64-unknown-linux-gnu.tar.gz',
        'gigastt_2.23.0_amd64.deb',
        'gigastt-model-int8_2.23.0_all.deb',
    ]
    windows = 'gigastt-2.23.0-x86_64-pc-windows-msvc.tar.gz'

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.original = {}
        for name in self.names:
            archive = self.root / name
            # Include literal CRLF, NUL and non-ASCII bytes: binary hashing
            # must not normalize the archive payload on any platform.
            data = b'fixture\r\n\x00\xff' + name.encode('ascii')
            archive.write_bytes(data)
            self.original[name] = data
            self.sidecar(name).write_bytes(self.canonical(name))
        # Match the GNU sha256sum binary-mode format emitted by Windows.
        self.sidecar(self.windows).write_bytes(self.canonical(self.windows).replace(b'  ', b' *', 1))

    def sidecar(self, name):
        return self.root / (name + '.sha256')

    def canonical(self, name):
        return hashlib.sha256(self.original[name]).hexdigest().encode('ascii') + b'  ' + name.encode('ascii') + b'\n'

    def normalize(self):
        return subprocess.run(['python3', str(SCRIPT), str(self.root),
                               '--normalize-checksums', self.tag],
                              text=True, capture_output=True)

    def assert_sources_unchanged(self):
        for name, data in self.original.items():
            self.assertEqual((self.root / name).read_bytes(), data)

    def test_accepts_exact_windows_binary_and_crlf_sidecars(self):
        name = self.names[0]
        self.sidecar(name).write_bytes(self.canonical(name).replace(b'\n', b'\r\n'))
        result = self.normalize()
        self.assertEqual(result.returncode, 0, result.stderr)
        for name in self.names:
            self.assertEqual(self.sidecar(name).read_bytes(), self.canonical(name))
        self.assert_sources_unchanged()
        self.assertEqual(self.normalize().returncode, 0)  # idempotent
        self.assertEqual({p.name for p in self.root.iterdir()},
                         set(self.names) | {n + '.sha256' for n in self.names})

    def test_bad_sidecar_never_partially_normalizes_another_asset(self):
        name = sorted(self.names)[-1]
        good = self.sidecar(self.windows).read_bytes()
        canonical = self.canonical(name)
        invalid = [
            b'0' * 64 + canonical[64:],
            canonical.replace(name.encode('ascii'), b'another.deb'),
            canonical.replace(b'  ', b' ?', 1),
            canonical.replace(b'  ', b'  ./', 1),
            canonical.rstrip(b'\n'),
            canonical + canonical,
            canonical + b'\n',
            canonical.replace(b'\n', b' \n'),
            canonical.upper(),
        ]
        for raw in invalid:
            with self.subTest(raw=raw):
                self.sidecar(name).write_bytes(raw)
                result = self.normalize()
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(self.sidecar(self.windows).read_bytes(), good)
                self.assertEqual(self.sidecar(name).read_bytes(), raw)
                self.assert_sources_unchanged()

    def test_missing_or_extra_entries_keep_all_other_sidecars_unchanged(self):
        name = self.names[0]
        good = self.sidecar(self.windows).read_bytes()
        sidecar = self.sidecar(name)
        sidecar.unlink()
        self.assertNotEqual(self.normalize().returncode, 0)
        self.assertEqual(self.sidecar(self.windows).read_bytes(), good)
        (self.root / name).unlink()  # whole expected pair absent
        self.assertNotEqual(self.normalize().returncode, 0)
        self.assertEqual(self.sidecar(self.windows).read_bytes(), good)
        (self.root / name).write_bytes(self.original[name])
        sidecar.write_bytes(self.canonical(name))
        for extra in ('extra.sha256', 'extra.tar.gz', 'SHA256SUMS.txt'):
            with self.subTest(extra=extra):
                f = self.root / extra
                f.write_bytes(b'extra')
                self.assertNotEqual(self.normalize().returncode, 0)
                self.assertEqual(self.sidecar(self.windows).read_bytes(), good)
                self.assertEqual(f.read_bytes(), b'extra')
                f.unlink()

    def test_rejects_symlink_or_special_input(self):
        name = self.names[0]
        good = self.sidecar(self.windows).read_bytes()
        alias = self.sidecar(name)
        alias.unlink()
        alias.symlink_to(self.sidecar(self.names[1]))
        self.assertNotEqual(self.normalize().returncode, 0)
        self.assertTrue(alias.is_symlink())
        self.assertEqual(self.sidecar(self.windows).read_bytes(), good)
        alias.unlink()
        alias.write_bytes(self.canonical(name))
        archive = self.root / name
        archive.unlink()
        archive.symlink_to(self.root / self.names[1])
        self.assertNotEqual(self.normalize().returncode, 0)
        self.assertTrue(archive.is_symlink())
        self.assertEqual(self.sidecar(self.windows).read_bytes(), good)
        archive.unlink()
        archive.write_bytes(self.original[name])
        alias.unlink()
        os.mkfifo(alias)
        self.assertNotEqual(self.normalize().returncode, 0)
        self.assertEqual(self.sidecar(self.windows).read_bytes(), good)

    def test_payload_corruption_rejected_before_rewrite(self):
        name = sorted(self.names)[-1]
        good = self.sidecar(self.windows).read_bytes()
        (self.root / name).write_bytes(self.original[name] + b'corruption')
        self.assertNotEqual(self.normalize().returncode, 0)
        self.assertEqual(self.sidecar(self.windows).read_bytes(), good)

    def test_normalized_inventory_satisfies_unchanged_combined_verifier(self):
        self.assertEqual(self.normalize().returncode, 0)
        # Subsequent original release steps generate the aggregate and signed
        # inventory. Only signature verification is mocked in this unit test.
        (self.root / 'SHA256SUMS.txt').write_bytes(b''.join(self.canonical(n) for n in self.names))
        (self.root / 'gigastt-2.23.0.cdx.json').write_bytes(b'fixture')
        for name in combined_verifier.application_asset_names(self.tag):
            if name.endswith('.minisig'):
                (self.root / name).write_bytes(b'fixture')
        pins = combined_verifier.local_application_assets(self.root, self.tag)
        with patch.object(combined_verifier, 'verify_signature') as verify:
            combined_verifier.verify_application_signatures(self.root, pins)
            self.assertEqual(verify.call_count, 12)


if __name__ == '__main__':
    unittest.main()
