#!/usr/bin/env python3
"""Model-free tests for the recognition smoke model provisioner."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


SCRIPTS = Path(__file__).resolve().parent
PROVISION = 'recognition-models.py'
HELPER = 'pinned_asr_models.py'
ASSETS = 'asr-performance-assets.json'


class RecognitionModelsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        scripts = self.root / 'scripts'
        scripts.mkdir()
        for name in (PROVISION, HELPER):
            shutil.copyfile(SCRIPTS / name, scripts / name)
        self.script = scripts / PROVISION
        self.assets_path = scripts / ASSETS
        self.assets = json.loads((SCRIPTS / ASSETS).read_text())
        self.contents = {name: f'test bytes for {name}' for name in self.assets['models']['rnnt']}
        self.assertEqual(len(self.contents), 4)
        self.assets['models']['rnnt'] = {
            name: hashlib.sha256(data.encode()).hexdigest() for name, data in self.contents.items()
        }
        self.write_assets()
        self.models = self.root / 'home with spaces' / '.gigastt' / 'models'
        self.cargo_log = self.root / 'cargo.json'
        bin_dir = self.root / 'bin'
        bin_dir.mkdir()
        cargo = bin_dir / 'cargo'
        cargo.write_text(f'#!{sys.executable}\n' + """
import json
import os
from pathlib import Path
import sys

args = sys.argv[1:]
Path(os.environ['CARGO_LOG']).write_text(json.dumps(args))
if os.environ['CARGO_MODE'] == 'fail':
    sys.exit(17)
if os.environ['CARGO_MODE'] == 'fill':
    models = Path(args[args.index('--model-dir') + 1])
    models.mkdir(parents=True, exist_ok=True)
    for filename, content in json.loads(os.environ['CARGO_MODELS']).items():
        path = models / filename
        if not path.exists():
            path.write_text(content)
""")
        cargo.chmod(0o700)
        self.env = {**os.environ, 'PATH': f'{bin_dir}{os.pathsep}{os.environ["PATH"]}',
                    'CARGO_LOG': str(self.cargo_log), 'CARGO_MODELS': json.dumps(self.contents)}

    def write_assets(self):
        self.assets_path.write_text(json.dumps(self.assets))

    def write_files(self):
        self.models.mkdir(parents=True)
        for name, data in self.contents.items():
            (self.models / name).write_text(data)

    def run_tool(self, *arguments, cargo_mode='fail'):
        return subprocess.run([sys.executable, '-B', str(self.script), *arguments],
                              cwd=self.root, env={**self.env, 'CARGO_MODE': cargo_mode},
                              text=True, capture_output=True, timeout=10)

    def assert_download(self):
        self.assertEqual(json.loads(self.cargo_log.read_text()), [
            'run', '-p', 'gigastt', '--', 'download', '--model-variant', 'rnnt',
            '--model-dir', str(self.models.resolve()), '--skip-diarization',
        ])

    def cache_key(self):
        result = self.run_tool('--cache-key')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertRegex(result.stdout, r'^cache_key=gigastt-rnnt-smoke-[0-9a-f]{64}\n$')
        return result.stdout

    def test_key_depends_only_on_pinned_rnnt_names_and_hashes(self):
        original = self.cache_key()
        pins = self.assets['models']['rnnt']
        self.assets['models']['rnnt'] = dict(reversed(list(pins.items())))
        self.assets['models']['e2e_rnnt'].clear()
        self.assets['audio'].clear()
        self.write_assets()
        self.assertEqual(self.cache_key(), original)
        name = next(iter(pins))
        self.assets['models']['rnnt'][name] = '0' * 64
        self.write_assets()
        self.assertNotEqual(self.cache_key(), original)
        self.assets['models']['rnnt'] = pins.copy()
        self.assets['models']['rnnt']['renamed.onnx'] = self.assets['models']['rnnt'].pop(name)
        self.write_assets()
        self.assertNotEqual(self.cache_key(), original)
        del self.assets['models']['rnnt']['renamed.onnx']
        self.write_assets()
        self.assertNotEqual(self.run_tool('--cache-key').returncode, 0)

    def test_exact_hit_skips_cargo_and_records_each_hash(self):
        self.write_files()
        result = self.run_tool('--provision', str(self.models))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(self.cargo_log.exists())
        for name, digest in self.assets['models']['rnnt'].items():
            self.assertIn(f'{digest}  {self.models.resolve() / name}', result.stdout)

    def test_cold_or_partial_cache_uses_original_downloader(self):
        for state in ('cold', 'partial'):
            with self.subTest(state=state):
                if state == 'partial':
                    (self.models / next(iter(self.contents))).unlink()
                    self.cargo_log.unlink()
                result = self.run_tool('--provision', str(self.models), cargo_mode='fill')
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assert_download()
                self.assertEqual({p.name: p.read_text() for p in self.models.iterdir()}, self.contents)

    def test_corrupt_members_are_rejected_even_after_downloader_success(self):
        self.write_files()
        for name, original in self.contents.items():
            with self.subTest(name=name):
                model = self.models / name
                model.write_text('corrupt')
                result = self.run_tool('--provision', str(self.models), cargo_mode='fill')
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(f'unpinned model: rnnt/{name}', result.stderr)
                self.assert_download()
                self.assertEqual(model.read_text(), 'corrupt')
                model.write_text(original)
                self.cargo_log.unlink()

    def test_incomplete_success_and_failed_downloader_stop_provisioning(self):
        incomplete = self.run_tool('--provision', str(self.models), cargo_mode='noop')
        self.assertNotEqual(incomplete.returncode, 0)
        self.assertIn('missing model file', incomplete.stderr)
        self.assert_download()
        self.cargo_log.unlink()
        failed = self.run_tool('--provision', str(self.models))
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn('exit status 17', failed.stderr)
        self.assert_download()

    def test_present_manifest_keeps_legacy_validation_even_for_exact_assets(self):
        self.write_files()
        manifest = self.models / 'manifest.toml'
        for dangling in (False, True):
            with self.subTest(dangling=dangling):
                if dangling:
                    manifest.symlink_to('missing.toml')
                else:
                    manifest.write_text('schema_version = 1\n')
                result = self.run_tool('--provision', str(self.models))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('manifest present: rnnt/manifest.toml', result.stdout)
                self.assert_download()
                manifest.unlink()
                self.cargo_log.unlink()

    def test_non_regular_model_never_counts_as_a_hit(self):
        self.write_files()
        name = next(iter(self.contents))
        model = self.models / name
        model.unlink()
        model.mkdir()
        result = self.run_tool('--provision', str(self.models), cargo_mode='fill')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(f'missing model file: rnnt/{name}', result.stderr)
        self.assert_download()

    def test_workflow_caches_exactly_the_pinned_model_names(self):
        workflow = (SCRIPTS.parent / '.github/workflows/ci.yml').read_text()
        cache = workflow.split('      - name: Cache pinned recognition bundle\n', 1)[1].split('\n      - name:', 1)[0]
        paths = cache.split('path: |\n', 1)[1].split('key:', 1)[0]
        self.assertCountEqual(paths.split(), [f'~/.gigastt/models/{name}' for name in self.contents])
        self.assertIn('key: ${{ steps.recognition-models.outputs.cache_key }}', cache)
        self.assertNotIn('restore-keys:', cache)


if __name__ == '__main__':
    unittest.main()
