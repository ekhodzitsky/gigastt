#!/usr/bin/env python3
"""Fail-closed whole-ASR comparison contract, without model downloads."""
import copy
import importlib.util
import unittest
from unittest.mock import call, patch
import tempfile
import json
import subprocess
import sys
from types import SimpleNamespace
import shutil
from pathlib import Path

spec = importlib.util.spec_from_file_location('asr', Path(__file__).with_name('asr-performance.py'))
asr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(asr)


def report():
    sample = {'cpu_affinity': '0-1', 'load_seconds': 1.0, 'first_seconds': 0.4, 'rss_kib': 400000,
              'peak_rss_kib': 500000, 'first_text': 'привет мир', 'provider': 'cpu', 'pool_size': 1, 'threads': 2,
              'cases': {name: {'seconds': 0.2, 'iterations': asr.ASSETS['workload'][name]['iterations'], 'duration': asr.ASSETS['workload'][name]['duration'], 'text': 'привет мир'}
                        for name in asr.CASES}}
    return {'cpu_affinity': [0, 1], 'inputs_verified': True, 'audio_sha256': {n: a['sha256'] for n, a in asr.ASSETS['workload'].items()},
            'harness_sha256': 'e'*64, 'protocol': 1, 'assets': copy.deepcopy(asr.ASSETS),
            'revisions': {'base': 'a'*40, 'candidate': 'b'*40},
            'binary_sha256': {'base': 'c'*64, 'candidate': 'd'*64},
            'heads': {h: {side: [copy.deepcopy(sample) for _ in range(7)]
                          for side in ['base', 'candidate']} for h in asr.HEADS}}


class ProvisioningTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.cache = Path(temporary.name) / 'models with spaces'
        assets = copy.deepcopy(asr.ASSETS)
        self.contents = {}
        for head, models in assets['models'].items():
            for name in models:
                data = f'fixture for {head}/{name}'.encode()
                models[name] = asr.hashlib.sha256(data).hexdigest()
                self.contents[head, name] = data
        self.assertEqual(len(self.contents), 8)
        self.enterContext(patch.object(asr, 'ASSETS', assets))
        self.enterContext(patch('builtins.print'))
        self.expected_downloads = [
            call('cargo', 'run', '--locked', '-p', 'gigastt', '--', 'download',
                 '--model-variant', head, '--model-dir', str(self.cache / head), '--skip-diarization')
            for head in ('rnnt', 'e2e_rnnt')
        ]

    def fill_missing(self, head=None):
        for (variant, name), data in self.contents.items():
            if head is not None and variant != head:
                continue
            model = self.cache / variant / name
            model.parent.mkdir(parents=True, exist_ok=True)
            if not model.exists():
                model.write_bytes(data)

    def download(self, *args):
        self.fill_missing(args[args.index('--model-variant') + 1])

    def test_cli_skips_downloader_on_exact_cache_hit(self):
        self.fill_missing()
        with patch.object(asr.sys, 'argv', ['asr-performance.py', '--provision-models', str(self.cache)]), \
             patch.object(asr, 'command') as download:
            asr.main()
        download.assert_not_called()

    def test_cold_cache_and_partial_cache_use_existing_downloader(self):
        for cached_head in (None, 'rnnt'):
            with self.subTest(cached_head=cached_head):
                if self.cache.exists():
                    shutil.rmtree(self.cache)
                if cached_head is not None:
                    self.fill_missing(cached_head)
                with patch.object(asr, 'command', side_effect=self.download) as download:
                    asr.provision_models(self.cache)
                self.assertEqual(download.call_args_list, self.expected_downloads)
                for (head, name), data in self.contents.items():
                    self.assertEqual((self.cache / head / name).read_bytes(), data)

    def test_every_corrupt_member_is_rejected_after_downloader_skips_it(self):
        self.fill_missing()
        for (head, name), data in self.contents.items():
            with self.subTest(head=head, name=name):
                model = self.cache / head / name
                model.write_bytes(b'corrupt')
                try:
                    with patch.object(asr, 'command', side_effect=self.download) as download, \
                         self.assertRaisesRegex(ValueError, f'unpinned model: {head}/{name}'):
                        asr.provision_models(self.cache)
                    self.assertEqual(download.call_args_list, self.expected_downloads)
                    self.assertEqual(model.read_bytes(), b'corrupt')
                finally:
                    model.write_bytes(data)

    def test_successful_download_exit_with_missing_files_fails(self):
        with patch.object(asr, 'command') as download, self.assertRaisesRegex(ValueError, 'missing model'):
            asr.provision_models(self.cache)
        self.assertEqual(download.call_args_list, self.expected_downloads)

    def test_downloader_failure_stops_provisioning(self):
        with patch.object(asr, 'command', side_effect=subprocess.CalledProcessError(17, 'cargo')) as download, \
             self.assertRaises(subprocess.CalledProcessError) as failure:
            asr.provision_models(self.cache)
        self.assertEqual(failure.exception.returncode, 17)
        self.assertEqual(download.call_args_list, self.expected_downloads[:1])

    def test_relative_cache_path_reaches_downloader_as_absolute(self):
        cache = Path(asr.os.path.relpath(self.cache))
        with patch.object(asr, 'command', side_effect=self.download) as download:
            asr.provision_models(cache)
        self.assertEqual(download.call_args_list, self.expected_downloads)

    def test_present_manifest_keeps_legacy_validation(self):
        self.fill_missing()
        manifest = self.cache / 'e2e_rnnt' / 'manifest.toml'
        for dangling in (False, True):
            if dangling and sys.platform == 'win32':
                continue
            with self.subTest(dangling=dangling):
                if dangling:
                    manifest.symlink_to('missing.toml')
                else:
                    manifest.write_text('schema_version = 1\n')
                try:
                    responses = [None, subprocess.CalledProcessError(17, 'cargo')]
                    with patch.object(asr, 'command', side_effect=responses) as download, \
                         self.assertRaises(subprocess.CalledProcessError):
                        asr.provision_models(self.cache)
                    self.assertEqual(download.call_args_list, self.expected_downloads)
                finally:
                    manifest.unlink()


class ComparisonTests(unittest.TestCase):
    def reviewed_report(self):
        r = report()
        review = json.loads(Path(asr.__file__).with_name('asr-reviewed-text.json').read_text())['reviews'][0]
        r['protocol'] = 2
        r['reviewed_text_sha256'] = asr.digest(Path(asr.__file__).with_name('asr-reviewed-text.json'))
        r['revisions']['base'] = review['base_revision']
        for side in ('base', 'candidate'):
            for sample in r['heads'][review['head']][side]:
                sample['cases'][review['case']]['text'] = review[f'{side}_text']
        return r

    def test_exact_reviewed_pair_passes_and_reports_review(self):
        r = self.reviewed_report()
        self.assertTrue(asr.check(r))
        self.assertEqual(len(r['applied_text_reviews']), 1)
        self.assertEqual(r['applied_text_reviews'][0]['case'], 'long.wav')

    def test_review_never_changes_protocol_one_acceptance(self):
        r = self.reviewed_report()
        r['protocol'] = 1
        with self.assertRaisesRegex(ValueError, 'transcript changed'):
            asr.check(r)

    def test_review_rejects_content_and_other_punctuation_changes(self):
        for old, new in [('тенге', 'рублей'), ('60 000', '61 000'),
                         ('будет', 'не будет'), ('?', '!')]:
            with self.subTest(old=old, new=new):
                r = self.reviewed_report()
                for s in r['heads']['e2e_rnnt']['candidate']:
                    s['cases']['long.wav']['text'] = s['cases']['long.wav']['text'].replace(old, new, 1)
                with self.assertRaises(ValueError):
                    asr.check(r)

    def test_review_rejects_wrong_scope_and_missing_fingerprint(self):
        mutations = [lambda r: r['revisions'].update(base='c' * 40),
                     lambda r: r['assets']['models']['rnnt'].clear(),
                     lambda r: r.pop('reviewed_text_sha256'),
                     lambda r: r.update(reviewed_text_sha256='0' * 64),
                     lambda r: r['heads'].update(rnnt=r['heads']['e2e_rnnt'])]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                r = self.reviewed_report()
                mutate(r)
                with self.assertRaises(ValueError):
                    asr.check(r)
        r = self.reviewed_report()
        for side in ('base', 'candidate'):
            for s in r['heads']['e2e_rnnt'][side]:
                s['cases']['golos_01.wav']['text'] = s['cases']['long.wav']['text']
        with self.assertRaises(ValueError):
            asr.check(r)

    def test_review_does_not_allow_mixed_repetitions(self):
        r = self.reviewed_report()
        r['heads']['e2e_rnnt']['candidate'][3]['cases']['long.wav']['text'] = r['heads']['e2e_rnnt']['base'][0]['cases']['long.wav']['text']
        with self.assertRaisesRegex(ValueError, 'repetition'):
            asr.check(r)

    def test_review_does_not_allow_resource_or_latency_regression(self):
        for metric in [*asr.LIMITS, *asr.CASES]:
            with self.subTest(metric=metric):
                r = self.reviewed_report()
                for s in r['heads']['e2e_rnnt']['candidate']:
                    if metric in asr.CASES:
                        s['cases'][metric]['seconds'] *= 2
                    else:
                        s[metric] *= 2
                        if metric == 'rss_kib': s['peak_rss_kib'] *= 2
                with self.assertRaisesRegex(ValueError, 'ASR regression'):
                    asr.check(r)

    def test_review_itself_rejects_lexical_change(self):
        r = self.reviewed_report()
        document = json.loads(Path(asr.__file__).with_name('asr-reviewed-text.json').read_text())
        document['reviews'][0]['candidate_text'] += ' нет'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'reviews.json'
            path.write_text(json.dumps(document))
            r['reviewed_text_sha256'] = asr.digest(path)
            with patch.object(asr, 'REVIEW_FILE', path):
                with self.assertRaisesRegex(ValueError, 'lexical'):
                    asr.check(r)

    def test_equal_pair_passes(self):
        self.assertTrue(asr.check(report()))

    def test_twofold_regression_in_each_phase_fails(self):
        for metric in ['load_seconds', 'first_seconds', 'rss_kib', 'peak_rss_kib', *asr.CASES]:
            with self.subTest(metric=metric):
                r = report()
                for sample in r['heads']['rnnt']['candidate']:
                    if metric in asr.CASES:
                        sample['cases'][metric]['seconds'] *= 2
                    else:
                        sample[metric] *= 2
                        if metric == 'rss_kib':
                            sample['peak_rss_kib'] *= 2
                with self.assertRaisesRegex(ValueError, 'ASR regression'): asr.check(r)

    def test_missing_invalid_or_changed_evidence_fails(self):
        mutations = [lambda r: r.update(cpu_affinity=[0, 0]),
                     lambda r: r['heads']['rnnt']['candidate'][0].update(cpu_affinity='2-3'),
                     lambda r: r['heads']['rnnt']['candidate'][0]['cases'][asr.CASES[0]].update(iterations=1),
                     lambda r: r.pop('inputs_verified'),
                     lambda r: r.update(protocol=True),
                     lambda r: r['heads']['rnnt']['candidate'][0].update(pool_size=True),
                     lambda r: r['heads']['rnnt']['candidate'][0].update(first_text={}),
                     lambda r: r['heads'].pop('e2e_rnnt'),
                     lambda r: r['heads']['rnnt']['base'].pop(),
                     lambda r: r['assets']['models']['rnnt'].clear(),
                     lambda r: r['binary_sha256'].pop('candidate'),
                     lambda r: r['heads']['rnnt']['candidate'][0]['cases'].pop(asr.CASES[0]),
                     lambda r: r['heads']['rnnt']['candidate'][0].update(provider='cuda'),
                     lambda r: r['heads']['rnnt']['candidate'][0]['cases'][asr.CASES[0]].update(text='привет'),
                     lambda r: r['heads']['rnnt']['candidate'][0]['cases'][asr.CASES[0]].update(duration=2)]
        for mutate in mutations:
            r = report(); mutate(r)
            with self.assertRaises(ValueError): asr.check(r)
        for value in [None, True, 0, -1, float('nan'), float('inf')]:
            r = report(); r['heads']['rnnt']['candidate'][0]['load_seconds'] = value
            with self.assertRaises(ValueError): asr.check(r)

    def test_one_timing_outlier_does_not_mask_or_create_regression(self):
        r = report(); r['heads']['rnnt']['candidate'][0]['load_seconds'] *= 5
        asr.check(r)
        for s in r['heads']['rnnt']['candidate'][1:]: s['load_seconds'] *= 2
        with self.assertRaises(ValueError): asr.check(r)

    def test_model_mismatch_fails_before_any_probe(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source' / 'rnnt'
            source.mkdir(parents=True)
            name = next(iter(asr.ASSETS['models']['rnnt']))
            (source / name).write_bytes(b'corrupt model')
            destination = root / 'destination'
            destination.mkdir()
            with patch.dict(asr.os.environ, {'GIGASTT_ASR_MODELS': str(source.parent)}):
                with self.assertRaisesRegex(ValueError, 'unpinned model'):
                    asr.prepare_assets(destination, root / 'audio')
            self.assertFalse((root / 'audio').exists())

    def test_missing_model_configuration_fails(self):
        with patch.dict(asr.os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, 'GIGASTT_ASR_MODELS'):
                asr.prepare_assets(Path('unused'), Path('unused'))

    def test_affinity_is_restored_after_failure(self):
        with patch.object(asr.os, 'sched_getaffinity', return_value={5, 7, 8}, create=True), \
             patch.object(asr.os, 'sched_setaffinity', create=True) as setter:
            with self.assertRaises(RuntimeError):
                with asr.pinned_cpus() as cpus:
                    self.assertEqual(cpus, [5, 7])
                    raise RuntimeError('failed subprocess')
            self.assertEqual(setter.call_args_list[0].args, (0, [5, 7]))
            self.assertEqual(setter.call_args_list[-1].args, (0, {5, 7, 8}))

    def test_build_uses_revision_config_and_failure_cleans_up(self):
        trees = []
        def command(*args, **kwargs):
            if args[:3] == ('git', 'worktree', 'add'):
                tree = Path(args[4]); trees.append(tree)
                (tree / 'crates/gigastt-core/tests').mkdir(parents=True)
                (tree / '.cargo').mkdir()
                (tree / '.cargo/config.toml').write_text('# revision configuration')
            elif args[:2] == ('git', '-C'):
                tree = Path(args[2])
                if args[3] == 'status':
                    path = tree / 'crates/gigastt-core/tests/asr_revision_probe.rs'
                    return SimpleNamespace(stdout='?? crates/gigastt-core/tests/asr_revision_probe.rs\n' if path.exists() else '')
            elif args[:3] == ('git', 'worktree', 'remove'):
                shutil.rmtree(args[4])
            return SimpleNamespace(stdout='a' * 40)
        def assets(models, audio):
            audio.mkdir()
            for name in asr.CASES: (audio / name).write_bytes(b'fixture')
        def fail_build(args, **kwargs):
            self.assertEqual((kwargs['cwd'] / '.cargo/config.toml').read_text(), '# revision configuration')
            self.assertTrue((kwargs['cwd'] / 'crates/gigastt-core/tests/asr_revision_probe.rs').is_file())
            self.assertEqual(args[-4:], ['--test', 'asr_revision_probe', '--no-run', '--message-format=json'])
            self.assertEqual(Path(args[5]).parts[-3:], ('asr-builds', 'base', 'a' * 40))
            return subprocess.CompletedProcess(args, 1, stdout='')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(base='base', candidate='candidate', output=root / 'output', target_dir=root / 'target')
            with patch.object(asr.sys, 'platform', 'linux'), patch.object(asr, 'command', command), \
                 patch.object(asr, 'prepare_assets', assets), patch.object(asr.subprocess, 'run', fail_build):
                with self.assertRaises(subprocess.CalledProcessError): asr.compare(args)
            self.assertEqual(len(trees), 1)
            self.assertFalse(trees[0].exists())
            with self.assertRaises(ValueError): asr.check(json.loads((args.output / 'report.json').read_text()))

    @unittest.skipUnless(sys.platform == "linux", "measurement runner requires Linux")
    def test_failed_rerun_cannot_leave_passing_report(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            evidence = output / 'report.json'
            evidence.write_text(json.dumps(report()))
            result = subprocess.run([sys.executable, str(Path(asr.__file__)),
                                     '--base', 'not a valid revision', '--output', str(output)],
                                    text=True, capture_output=True, timeout=30)
            self.assertNotEqual(result.returncode, 0)
            with self.assertRaises(ValueError): asr.check(json.loads(evidence.read_text()))

    def test_dedicated_probe_artifact_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tree = root / 'source'
            package = tree / 'crates/gigastt-core'
            package.mkdir(parents=True)
            (tree / 'Cargo.toml').write_text('[workspace.package]\nversion = "2.24.0"\n')
            (package / 'Cargo.toml').write_text('[package]\nversion.workspace = true\n[features]\ndefault = ["file-decode"]\nfile-decode = []\n')
            target, command = asr.build_role_args(tree, root / 'targets', 'candidate', 'b' * 40)
            binary = target / 'release/deps/probe'
            binary.parent.mkdir(parents=True)
            binary.write_bytes(b'fixture')
            row = {'reason': 'compiler-artifact', 'package_id': 'path+' + package.as_uri() + '#2.24.0',
                   'profile': {'opt_level': '3', 'debuginfo': 0, 'debug_assertions': False, 'overflow_checks': False, 'test': True},
                   'features': ['default', 'file-decode'], 'fresh': False, 'executable': str(binary),
                   'target': {'name': 'asr_revision_probe', 'kind': ['test'], 'crate_types': ['bin'],
                              'src_path': str(package / 'tests/asr_revision_probe.rs'), 'test': True}}
            finish = {'reason': 'build-finished', 'success': True}
            self.assertEqual(asr.dedicated_executable([row, finish], tree, target), binary)
            for change in ({'fresh': True}, {'features': []}, {'package_id': 'other'},
                           {'profile': {'test': True}}, {'executable': str(root / 'other')},
                           {'target': {**row['target'], 'kind': ['rlib']}},
                           {'target': {**row['target'], 'src_path': str(package / 'src/lib.rs')}}):
                with self.subTest(change=change), self.assertRaises((ValueError, OSError)):
                    asr.dedicated_executable([{**row, **change}, finish], tree, target)
            for invalid in ([row, row, finish], [row], [row, {**finish, 'success': False}]):
                with self.assertRaises(ValueError):
                    asr.dedicated_executable(invalid, tree, target)
            self.assertEqual(command[-4:], ['--test', 'asr_revision_probe', '--no-run', '--message-format=json'])
            self.assertNotEqual(asr.build_role_args(tree, root/'targets', 'base', 'b'*40)[0], target)
            self.assertNotEqual(asr.build_role_args(tree, root/'targets', 'candidate', 'a'*40)[0], target)
            with self.assertRaises(ValueError):
                asr.build_role_args(tree, tree/'targets', 'candidate', 'b'*40)

    def test_dedicated_probe_exact_listing_and_execution(self):
        asr.check_listing('test_asr_revision_probe: test\n\n1 test, 0 benchmarks\n')
        asr.check_invocation('test test_asr_revision_probe ... ok\n\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out')
        with self.assertRaises(ValueError):
            asr.check_listing('inference::engine::test_asr_revision_probe: test\n\n1 test, 0 benchmarks')
        with self.assertRaises(ValueError):
            asr.check_invocation('test test_asr_revision_probe ... FAILED')

    def test_dedicated_probe_overlay_exact_and_clean(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(['git', 'init', '-q', str(root)], check=True)
            path = root / 'crates/gigastt-core/tests/fixture.rs'
            path.parent.mkdir(parents=True)
            path.write_text('// fixture\n')
            subprocess.run(['git', '-C', str(root), 'add', '.'], check=True)
            subprocess.run(['git', '-C', str(root), '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid', 'commit', '-qm', 'fixture'], check=True)
            revision = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
            harness = (Path(asr.__file__).with_name('asr-revision-probe.rs')).read_bytes()
            with self.assertRaises(ValueError):
                asr.install_probe(root, 'a'*40, harness)
            asr.install_probe(root, revision, harness)
            self.assertEqual(path.with_name('asr_revision_probe.rs').read_bytes(), harness)
            with self.assertRaises(ValueError):
                asr.install_probe(root, revision, harness)

    def test_release_rejects_missing_or_unsuccessful_asr_job(self):
        spec = importlib.util.spec_from_file_location('gates', Path(__file__).with_name('performance-gates.py'))
        gates = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gates)
        run = {'id': 10, 'head_sha': 'a' * 40, 'event': 'workflow_dispatch',
               'head_branch': 'main', 'status': 'completed', 'conclusion': 'success'}
        jobs = [{'name': name, 'conclusion': 'success'} for name in gates.REQUIRED_JOBS
                if name != 'ASR performance']
        with self.assertRaises(ValueError): gates.check_release([run], jobs, 'a' * 40)
        for result in ['failure', 'cancelled', 'skipped', None]:
            with self.subTest(result=result), self.assertRaises(ValueError):
                gates.check_release([run], jobs + [{'name': 'ASR performance', 'conclusion': result}], 'a' * 40)
        self.assertEqual(gates.check_release([run], jobs + [{'name': 'ASR performance', 'conclusion': 'success'}], 'a' * 40), 10)

    def test_ci_and_release_require_comparison(self):
        root = Path(__file__).resolve().parents[1]
        ci = (root / '.github/workflows/ci.yml').read_text()
        provisioning = ci.split('      - name: Provision both pinned ASR heads\n', 1)[1].split('\n      - name:', 1)[0]
        self.assertIn('python3 scripts/asr-performance.py --provision-models "$HOME/.gigastt/asr-performance-models"',
                      provisioning)
        smoke = ci.split('  model-smoke:', 1)[1].split('\n  e2e-tests:', 1)[0]
        self.assertIn('asr-performance', smoke)
        self.assertIn('ASR_RESULT: ${{ needs.asr-performance.result }}', smoke)
        self.assertIn('test "$ASR_RESULT" = success', smoke)
        self.assertIn('ASR performance', (root / 'scripts/performance-gates.py').read_text())


if __name__ == '__main__': unittest.main()
