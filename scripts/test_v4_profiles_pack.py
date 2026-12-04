#!/usr/bin/env python3
"""Model-free strict multi-volume delivery tests."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import subprocess

import package_v4_profiles as p


class SupplementalPackTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.src = self.root / 'source'
        self.src.mkdir()
        self.names = ['manifest.toml', 'a' * 111 + '.bin', 'tensor.bin']
        self.contents = [b'family = "test"\n', b'A' * 1400, b'B' * 1600]
        self.files = {}
        self.sources = {}
        for name, content in zip(self.names, self.contents):
            path = self.src / name
            path.write_bytes(content)
            dest = 'file/' + name
            self.files[dest] = p.Payload(len(content), hashlib.sha256(content).hexdigest())
            self.sources[dest] = path
        self.plan = p.make_plan('fixture-fp32-v1', self.files, b'{"source":"fixture"}\n', b'fixture license\n', raw_cap=4096)

    def built(self):
        path = p.build_bundle(self.plan, self.sources, self.root / 'archives')
        return path, p.digest(path.read_bytes())

    def test_deterministic_two_volume_long_alias(self):
        index, checksum = self.built()
        self.assertEqual(len(self.plan.volumes), 2)
        self.assertEqual(p.reproduce_bundle(self.plan, self.sources, index, checksum), p.read_index(self.plan, index, checksum))
        destination = self.root / 'installed'
        p.install_bundle(self.plan, index, checksum, destination)
        self.assertEqual({str(x.relative_to(destination)): x.read_bytes() for x in destination.rglob('*') if x.is_file() and x.parent.name == 'file'},
                         {'file/' + name: content for name, content in zip(self.names, self.contents)})
        self.assertTrue((destination / 'LICENSE-GigaAM').is_file())
        with self.assertRaises(FileExistsError):
            p.install_bundle(self.plan, index, checksum, destination)
        self.assertEqual((destination / 'file/tensor.bin').read_bytes(), self.contents[-1])

    def test_wrong_source_and_symlink_fail_atomic(self):
        path = self.sources['file/tensor.bin']
        path.write_bytes(b'C' * len(self.contents[-1]))
        with self.assertRaises(ValueError):
            p.build_bundle(self.plan, self.sources, self.root / 'rejected')
        self.assertFalse((self.root / 'rejected').exists())
        path.unlink()
        path.symlink_to(self.src / self.names[1])
        with self.assertRaises(OSError):
            p.build_bundle(self.plan, self.sources, self.root / 'rejected-link')
        self.assertFalse((self.root / 'rejected-link').exists())

    def test_invalid_destination_names_and_profiles(self):
        for name in ['file/../escape', '/abs', 'file/sub/child', 'unknown/model', 'file/..', 'file/a\\b']:
            with self.subTest(name=name), self.assertRaises(ValueError):
                p.make_plan('fixture-v1', {name: p.payload(b'x')}, b'{}', b'license')
        with self.assertRaises(ValueError):
            p.make_plan('../bad', self.files, b'{}', b'license')

    def test_bad_index_hash_profile_order_and_noncanonical(self):
        index, checksum = self.built()
        doc = json.loads(index.read_bytes())
        for mutate in [lambda x: x.update(bundle='other'), lambda x: x['volumes'].reverse(), lambda x: x['volumes'][0].update(bytes=True), lambda x: x['volumes'][0].update(sha256=None), lambda x: x['volumes'].append(x['volumes'][0]), lambda x: x.update(unknown=True)]:
            value = json.loads(json.dumps(doc)); mutate(value)
            bad = self.root / 'bad-index.json'; bad.write_bytes(p.canonical_json(value))
            with self.assertRaises(ValueError):
                p.read_index(self.plan, bad, p.digest(bad.read_bytes()))
        with self.assertRaises(ValueError):
            p.read_index(self.plan, index, '0' * 64)
        noncanonical = self.root / 'plain.json'; noncanonical.write_text(json.dumps(doc, indent=4))
        with self.assertRaises(ValueError):
            p.read_index(self.plan, noncanonical, p.digest(noncanonical.read_bytes()))

    def test_missing_or_extra_archive_and_corrupt_gzip_fail_atomic(self):
        index, checksum = self.built()
        doc = p.read_index(self.plan, index, checksum)
        archive = index.parent / doc['volumes'][-1]['name']
        saved = archive.read_bytes(); archive.unlink()
        with self.assertRaises((OSError, ValueError)):
            p.install_bundle(self.plan, index, checksum, self.root / 'missing')
        self.assertFalse((self.root / 'missing').exists())
        archive.write_bytes(saved + b'extra')
        with self.assertRaises(ValueError):
            p.install_bundle(self.plan, index, checksum, self.root / 'extra')
        self.assertFalse((self.root / 'extra').exists())
        archive.write_bytes(saved[:-4])
        with self.assertRaises(ValueError):
            p.install_bundle(self.plan, index, checksum, self.root / 'truncated')
        self.assertFalse((self.root / 'truncated').exists())

    def test_authentic_outer_index_cannot_authorize_noncanonical_tar(self):
        index, checksum = self.built()
        doc = p.read_index(self.plan, index, checksum)
        archive = index.parent / doc['volumes'][0]['name']
        original = gzip.decompress(archive.read_bytes())
        for i, malicious in enumerate([b'../escape' + b'\0' * 91 + original[100:], original + b'\0', original]):
            altered = gzip.compress(malicious, compresslevel=1, mtime=0)
            if i == 2:
                altered += gzip.compress(b'other', mtime=0)
            archive.write_bytes(altered)
            doc['volumes'][0].update(bytes=len(altered), sha256=p.digest(altered)); index.write_bytes(p.canonical_json(doc))
            destination = self.root / f'unsafe-{i}'
            with self.assertRaises((ValueError, OSError)):
                p.install_bundle(self.plan, index, p.digest(index.read_bytes()), destination)
            self.assertFalse(destination.exists())
            self.assertFalse((self.root / 'escape').exists())

    def test_unexpected_archive_name_and_install_closure(self):
        index, checksum = self.built()
        extra = index.parent / f'{self.plan.bundle}-part99-of99.tar.gz'
        extra.write_bytes(b'unexpected')
        with self.assertRaises(ValueError):
            p.install_bundle(self.plan, index, checksum, self.root / 'extra-name')
        extra.unlink()
        destination = self.root / 'complete'
        p.install_bundle(self.plan, index, checksum, destination)
        (destination / 'extra-directory').mkdir()
        with self.assertRaises(ValueError):
            p.verify_installed(self.plan, destination)
        (destination / 'extra-directory').rmdir()
        os.mkfifo(destination / 'unexpected-fifo')
        with self.assertRaises(ValueError):
            p.verify_installed(self.plan, destination)

    def test_signature_failure_precedes_install(self):
        index, checksum = self.built()
        output = self.root / 'bad-signature'
        with patch.object(p, 'verify_signature', side_effect=subprocess.CalledProcessError(1, ['minisign'])) as check:
            with self.assertRaises(subprocess.CalledProcessError):
                p.install_bundle(self.plan, index, checksum, output, signature=self.root / 'signature', public_key=self.root / 'key')
            self.assertEqual(check.call_count, 1)
        self.assertFalse(output.exists())

    def test_explicit_offline_rejects_download(self):
        with self.assertRaises(SystemExit) as error:
            p.main(['--offline', '--bundle', 'any', 'download', '--url', 'https://example.invalid/index.json', '--index-sha256', '0' * 64, '--destination', str(self.root / 'never')])
        self.assertEqual(error.exception.code, 2)
        self.assertFalse((self.root / 'never').exists())

    def test_download_uses_only_bound_volume_names(self):
        index, checksum = self.built()
        doc = p.read_index(self.plan, index, checksum)
        names = {row['name'] for row in doc['volumes']}
        seen = []
        dest = self.root / 'destination-filesystem' / 'downloaded'
        def fake_fetch(url, output, cap):
            self.assertEqual(output.parent.parent, dest.parent)
            name = url.split('/')[-1]
            self.assertTrue(name == 'index.json' or name in names)
            data = (index.parent / name).read_bytes()
            self.assertLessEqual(len(data), cap)
            output.write_bytes(data)
            seen.append(name)
            return output
        with patch.object(p, 'download_bounded', side_effect=fake_fetch):
            p.download_bundle(self.plan, 'https://example.invalid/release/index.json', checksum, dest)
            self.assertEqual(seen, ['index.json'] + [row['name'] for row in doc['volumes']])
            self.assertEqual((dest / 'file/tensor.bin').read_bytes(), self.contents[-1])
            self.assertEqual(list(dest.parent.iterdir()), [dest])

    def test_signed_download_without_verifier_fails_before_network(self):
        destination = self.root / 'never'
        with patch('shutil.which', return_value=None), patch.object(
            p, 'download_bounded', side_effect=AssertionError('network forbidden')
        ), self.assertRaises(SystemExit) as error:
            p.main([
                '--bundle', 'gigaam-v4-vad-fp32-cpu-v1', 'download',
                '--url', 'https://example.invalid/release/index.json',
                '--index-sha256', '0' * 64, '--destination', str(destination),
                '--signature', str(self.root / 'index.minisig'),
                '--public-key', str(self.root / 'key.pub'),
            ])
        self.assertEqual(error.exception.code, 2)
        self.assertFalse(destination.exists())

    def test_unverified_download_index_cannot_trigger_volume_requests(self):
        index, checksum = self.built()
        url = 'https://example.invalid/release/index.json'
        signature = self.root / 'index.minisig'
        public_key = self.root / 'key.pub'
        destination = self.root / 'never'

        def index_only(requested, output, cap):
            self.assertEqual(requested, url)
            self.assertEqual(cap, p.INDEX_CAP)
            output.write_bytes(index.read_bytes())
            return output

        for expected, error in [
            ('0' * 64, ValueError),
            (checksum, subprocess.CalledProcessError),
        ]:
            with self.subTest(error=error), patch.object(
                p, 'download_bounded', side_effect=index_only
            ) as fetch, patch.object(
                p, 'verify_signature',
                side_effect=subprocess.CalledProcessError(1, ['minisign']),
            ) as verify:
                with self.assertRaises(error):
                    p.download_bundle(
                        self.plan, url, expected, destination,
                        signature=signature, public_key=public_key,
                    )
                self.assertEqual(fetch.call_count, 1)
                self.assertEqual(verify.call_count, int(expected == checksum))
                self.assertFalse(destination.exists())

    def test_signature_arguments_are_paired(self):
        index, checksum = self.built()
        with self.assertRaises(ValueError):
            p.install_bundle(self.plan, index, checksum, self.root / 'unverified', public_key=self.root / 'key')
        self.assertFalse((self.root / 'unverified').exists())


class QualifiedCatalogueTests(unittest.TestCase):
    def test_bundled_catalogue_matches_release_source(self):
        models = Path(__file__).resolve().parents[1] / 'models'
        source = models / p.CATALOGUE_ROOT.name
        bundled = p.CATALOGUE_ROOT
        names = {file.name for file in source.iterdir()}
        self.assertEqual({file.name for file in bundled.iterdir()}, names)
        for name in names:
            self.assertEqual((bundled / name).read_bytes(), (source / name).read_bytes(), name)
        release = json.loads((models / 'v4-release-manifest.json').read_bytes())
        for bundle in release['bundles']:
            if 'index' in bundle:
                expected = bundle['trusted_plan_sha256']
                self.assertEqual(p.catalogue_plan(bundle['id']).trusted_plan_sha256, expected)

    def test_exact_qualified_inventory_and_volume_partition(self):
        expected = {
            'gigaam-v4-ctc-fp32-cpu-v1': (13, 1_903_882_079, 2),
            'gigaam-multilingual-v2-rnnt-fp32-cpu-file-v1': (510, 3_118_891_325, 2),
            'gigaam-multilingual-v2-rnnt-fp32-cpu-native-v1': (545, 3_119_282_506, 2),
            'gigaam-v4-vad-fp32-cpu-v1': (1, 8_052_754, 1),
        }
        for bundle, counts in expected.items():
            plan = p.catalogue_plan(bundle)
            actual = (len(plan.runtime), sum(x.size for x in plan.runtime.values()), len(plan.volumes))
            self.assertEqual(actual, counts)
            self.assertEqual(len({m.destination for v in plan.volumes for m in v.members.values() if m.destination in plan.runtime}), counts[0])
            for volume in plan.volumes:
                raw = sum(p.tar_cost(m.payload.size) for m in volume.members.values())
                self.assertLessEqual(raw + p.end_padding(raw), p.RAW_VOLUME_CAP)
                for alias, member in volume.members.items():
                    self.assertEqual(len(p.header(alias, member.payload.size)), 512)
        ml = p.catalogue_plan('gigaam-multilingual-v2-rnnt-fp32-cpu-native-v1')
        self.assertTrue(any(len(name.split('/')[-1]) > 100 for name in ml.runtime))
        for unknown in ['gigaam-v4-rnnt-fp32-cpu-v1', 'gigaam-v4-ctc-int8-cpu-v1']:
            with self.assertRaises(ValueError):
                p.catalogue_plan(unknown)


if __name__ == '__main__':
    unittest.main()
