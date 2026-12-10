#!/usr/bin/env python3
"""Revision comparisons must execute their own Cargo artifacts, without models."""
import hashlib
import importlib.util
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import revision_build


class RevisionBuildTests(unittest.TestCase):
    def test_artifact_outside_revision_target_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / 'other/probe'
            binary.parent.mkdir()
            binary.write_bytes(b'wrong revision')
            with self.assertRaisesRegex(ValueError, 'outside'):
                revision_build.executable_record(binary, root / 'candidate')

    def test_symlink_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / 'candidate'
            target.mkdir()
            outside = root / 'base-probe'
            outside.write_bytes(b'base')
            (target / 'probe').symlink_to(outside)
            with self.assertRaisesRegex(ValueError, 'outside'):
                revision_build.executable_record(target / 'probe', target)

    def test_same_package_and_mtimes_execute_distinct_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = []
            for label, literal in [('base', 'BASE'), ('candidate', 'HEAD')]:
                source = root / label
                (source / 'src').mkdir(parents=True)
                (source / 'Cargo.toml').write_text(
                    '[package]\nname="revision-probe"\nversion="0.1.0"\nedition="2021"\n')
                (source / 'src/main.rs').write_text(f'fn main() {{ println!("{literal}"); }}\n')
                for name in ['Cargo.toml', 'src/main.rs']:
                    os.utime(source / name, (1_600_000_000, 1_600_000_000))
                subprocess.run(['git', 'init', '-q', str(source)], check=True)
                subprocess.run(['git', '-C', str(source), 'add', '.'], check=True)
                subprocess.run(['git', '-C', str(source), '-c', 'user.name=Test',
                                '-c', 'user.email=test@example.invalid', 'commit', '-qm', label], check=True)
                revision = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
                target = revision_build.target_directory(root / 'builds', label, revision)
                record = revision_build.build(source, target, ['build', '--offline'], root / f'{label}.jsonl')
                self.assertEqual(record['source_revision'], revision)
                self.assertEqual(len(record['executables']), 1)
                binary = record['executables'][0]['path']
                self.assertEqual(subprocess.check_output([binary], text=True).strip(), literal)
                self.assertEqual({k: record['executables'][0][k] for k in ('path', 'sha256')},
                                 revision_build.executable_record(Path(binary), target))
                records.append(record)
            self.assertNotEqual(records[0]['target_dir'], records[1]['target_dir'])
            self.assertNotEqual(records[0]['executables'][0]['sha256'], records[1]['executables'][0]['sha256'])

    def test_targets_remain_distinct_for_identical_revisions(self):
        self.assertNotEqual(revision_build.target_directory('/tmp/builds', 'base', 'a' * 40),
                            revision_build.target_directory('/tmp/builds', 'candidate', 'a' * 40))
        with self.assertRaises(ValueError):
            revision_build.target_directory('/tmp/builds', '../other', 'a' * 40)

    def test_speaker_builds_use_revision_targets_and_injected_source_hash(self):
        source = Path(__file__).with_name('compare-speaker-revisions.py').read_text()
        self.assertIn('target_directory(', source)
        self.assertIn("provenance['injected_harness_sha256']", source)
        self.assertIn('executable_record(tests[0], target_dir)', source)
        self.assertNotIn("'--target-dir', str(ROOT / 'target')", source)

    def test_workflow_shares_only_criterion_data(self):
        workflow = (Path(__file__).resolve().parent.parent / '.github/workflows/ci.yml').read_text()
        bench = workflow.split('\n  bench:\n', 1)[1].split('\n  coverage-e2e:', 1)[0]
        self.assertIn('scripts/compare-benchmark-revisions.py', bench)
        self.assertIn('CRITERION_HOME:', bench)
        self.assertNotIn('--target-dir "$GITHUB_WORKSPACE/target"', bench)
        self.assertIn('--bin performance-gates -- criterion-paired', bench)
        self.assertIn('--tokenizer-paired-dir target/tokenizer-paired', bench)
        self.assertIn('target/criterion target/tokenizer-paired', bench)
        self.assertNotIn('--bin performance-gates -- criterion target/criterion', bench)
        self.assertIn('RUSTUP_TOOLCHAIN: 1.100.1-x86_64-unknown-linux-gnu', bench)
        self.assertIn('toolchain: 1.100.1', bench)
        compare = bench.split('- name: Compare independently built revisions', 1)[1]
        compare, gate = compare.split('- name: Require complete measurements and reject regressions', 1)
        gate = gate.split('- name: Record physical performance identity', 1)[0]
        self.assertIn('args=(--base "$BASE_SHA" --tokenizer-paired-dir target/tokenizer-paired)',
                      compare)
        self.assertIn('if [[ "$MEASUREMENT_PILOT" == "true" ]]; then', compare)
        self.assertIn('args+=(--tokenizer-shadow-dir target/tokenizer-shadow)', compare)
        for step in (compare, gate):
            self.assertEqual(re.findall(r'(?m)^\s*if: (.+)$', step),
                             ["steps.identity.outputs.reused != 'true'"])
            self.assertNotRegex(step, r'(?m)^\s*continue-on-error:')
        proof = bench.split('- name: Check accepted physical performance identity', 1)[1]
        proof = proof.split('- name: Compare independently built revisions', 1)[0]
        self.assertIn('id: identity', proof)
        self.assertIn('scripts/identity-tools/target/debug/performance-identity check bench', proof)
        self.assertNotRegex(proof, r'(?m)^\s*(?:if|continue-on-error):')
        self.assertIn('args=(--base "$BASE_SHA" --candidate "$GITHUB_SHA")', gate)
        self.assertIn('MEASUREMENT_PILOT: ${{ inputs.measurement_pilot }}', gate)
        self.assertIn('if [[ "$MEASUREMENT_PILOT" != "true" ]]; then', gate)
        self.assertIn('args+=(--retained-only)', gate)
        self.assertIn('name: tokenizer-paired-report', bench)
        self.assertIn('path: target/tokenizer-paired/', bench)


class SpeakerCandidateCheckTests(unittest.TestCase):
    def setUp(self):
        script = Path(__file__).with_name('compare-speaker-revisions.py')
        spec = importlib.util.spec_from_file_location('compare_speaker', script)
        self.comparator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.comparator)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.binary = self.root / 'candidate-probe'
        self.binary.write_bytes(b'candidate')
        self.sha = hashlib.sha256(self.binary.read_bytes()).hexdigest()
        root_patch = mock.patch.object(self.comparator, 'ROOT', self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)

    def child(self, args, **kwargs):
        name = args[1]
        if '--list' in args:
            return subprocess.CompletedProcess(args, 0, f'{name}: test\n\n1 test, 0 benchmarks\n')
        return subprocess.CompletedProcess(args, 0,
            f'running 1 test\ntest {name} ... ok\n'
            'test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 9 filtered out')

    def test_exact_three_candidate_processes_and_existing_logs(self):
        with mock.patch.object(self.comparator.subprocess, 'run', side_effect=self.child) as run:
            records = self.comparator.run_candidate_model_checks(self.binary, self.sha)
        executions = [c for c in run.call_args_list if '--nocapture' in c.args[0]]
        self.assertEqual(len(executions), 3)
        expected_names = [
            'inference::diarization::model_tests::test_speaker_quality_and_latency_against_cpu_oracle',
            'inference::diarization::model_tests::test_speaker_resource_probe',
            'inference::diarization::model_tests::test_speaker_resource_probe',
        ]
        self.assertEqual([c.args[0][1] for c in executions], expected_names)
        self.assertEqual([c.kwargs['env'].get('GIGASTT_SPEAKER_RESOURCE_BACKEND')
                          for c in executions], [None, 'production', 'legacy-tract'])
        for call in executions:
            self.assertEqual(call.args[0][2:],
                             ['--ignored', '--exact', '--test-threads=1', '--nocapture'])
            self.assertEqual(call.kwargs['cwd'], self.root)
        self.assertEqual({p.name for p in self.root.glob('*.log')},
                         {'speaker-performance.log', 'speaker-resources-production.log',
                          'speaker-resources-legacy-tract.log'})
        self.assertEqual(len(records), 3)
        self.assertTrue(all(r['binary_sha256'] == self.sha for r in records))

    def test_missing_listing_and_empty_test_fail_closed(self):
        for response in ('0 tests, 0 benchmarks', 'wrong: test\n1 test, 0 benchmarks',
                         'wrong: test\nwrong: test\n2 tests, 0 benchmarks'):
            with self.subTest(response=response), mock.patch.object(
                    self.comparator.subprocess, 'run',
                    return_value=subprocess.CompletedProcess([], 0, response)) as run:
                with self.assertRaises(ValueError):
                    self.comparator.run_candidate_model_checks(self.binary, self.sha)
                self.assertEqual(run.call_count, 1)
        def no_test(args, **kwargs):
            if '--list' in args:
                return self.child(args, **kwargs)
            return subprocess.CompletedProcess(args, 0, 'test result: ok. 0 passed')
        with mock.patch.object(self.comparator.subprocess, 'run', side_effect=no_test) as run:
            with self.assertRaises(ValueError):
                self.comparator.run_candidate_model_checks(self.binary, self.sha)
            self.assertEqual(run.call_count, 2)

    def test_failure_log_retained_and_modified_binary_rejected(self):
        def failed(args, **kwargs):
            if '--list' in args:
                return self.child(args, **kwargs)
            return subprocess.CompletedProcess(args, 1, 'failed candidate test')
        with mock.patch.object(self.comparator.subprocess, 'run', side_effect=failed):
            with self.assertRaises(subprocess.CalledProcessError):
                self.comparator.run_candidate_model_checks(self.binary, self.sha)
        self.assertEqual((self.root / 'speaker-performance.log').read_text(),
                         'failed candidate test')
        self.binary.write_bytes(b'wrong executable')
        with mock.patch.object(self.comparator.subprocess, 'run') as run:
            with self.assertRaises(ValueError):
                self.comparator.run_candidate_model_checks(self.binary, self.sha)
            run.assert_not_called()

    def test_timeout_and_mutation_after_listing_stop(self):
        def timeout(args, **kwargs):
            if '--list' in args:
                return self.child(args, **kwargs)
            raise subprocess.TimeoutExpired(args, 180, output=b'partial test')
        with mock.patch.object(self.comparator.subprocess, 'run', side_effect=timeout) as run:
            with self.assertRaises(subprocess.TimeoutExpired):
                self.comparator.run_candidate_model_checks(self.binary, self.sha)
            self.assertEqual(run.call_count, 2)
        self.assertEqual((self.root / 'speaker-performance.log').read_bytes(), b'partial test')
        def mutate(args, **kwargs):
            self.binary.write_bytes(b'changed after exact listing')
            return self.child(args, **kwargs)
        with mock.patch.object(self.comparator.subprocess, 'run', side_effect=mutate) as run:
            with self.assertRaises(ValueError):
                self.comparator.run_candidate_model_checks(self.binary, self.sha)
            self.assertEqual(run.call_count, 1)

    def test_workflow_requires_candidate_checks_before_existing_pairs(self):
        # Inspect tracked workflow from the test module, not the synthetic cwd.
        workflow = (Path(__file__).resolve().parent.parent / '.github/workflows/ci.yml').read_text()
        speaker = workflow.split('  speaker-performance:\n', 1)[1].split('  asr-performance:', 1)[0]
        self.assertIn('--candidate-model-checks', speaker)
        self.assertNotIn('cargo test -p gigastt-core --release', speaker)
        for name in ('speaker-performance.log', 'speaker-resources-*.log',
                     'target/speaker-revisions/'):
            self.assertIn(name, speaker)
        source = Path(__file__).with_name('compare-speaker-revisions.py').read_text()
        self.assertLess(source.index("report['candidate_model_checks'] ="),
                        source.index('for round_index in range(7):'))


class PairedBenchmarkRoutingTests(unittest.TestCase):
    def setUp(self):
        script = Path(__file__).with_name('compare-benchmark-revisions.py')
        spec = importlib.util.spec_from_file_location('compare_benchmarks', script)
        self.comparator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.comparator)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.base_source = self.root / 'base'
        self.candidate_source = self.root / 'candidate'
        self.reports = self.root / 'criterion'
        self.paired = self.root / 'tokenizer-paired'
        self.shadow = self.root / 'tokenizer-shadow'
        self.base = 'a' * 40
        self.candidate = 'b' * 40
        self.names = ('tokenizer', 'ctc_beam', 'decode', 'file_scheduling',
                      'mel', 'raw_telephony', 'resample', 'transcript_snapshot')
        self.records = {}
        for label,revision in [('base', self.base), ('candidate', self.candidate)]:
            target_dir = str(self.root / label / revision)
            self.records[label] = {
                'source_revision': revision, 'target_dir': target_dir,
                'executables': [{'target': name, 'kind': ['bench'],
                                 'path': str(Path(target_dir) / name)}
                                for name in self.names],
            }

    def metadata(self, names=None):
        return {'packages': [{'name': 'gigastt-core', 'targets': [
            {'name': name, 'kind': ['bench']} for name in
            (self.names if names is None else names)]}]}

    def test_paired_build_selects_exact_seven_and_checks_both_manifests(self):
        with mock.patch.object(self.comparator.subprocess, 'check_output',
                               return_value=json.dumps(self.metadata())) as metadata:
            for source in (self.base_source, self.candidate_source):
                args = self.comparator.benchmark_build_args(source, paired=self.paired)
                self.assertEqual(args, ['bench', '-p', 'gigastt-core', '--locked',
                    '--features', '__internals', '--no-run',
                    *[arg for name in sorted(set(self.names) - {'tokenizer'})
                      for arg in ('--bench', name)]])
            self.assertEqual([call.kwargs['cwd'] for call in metadata.call_args_list],
                             [self.base_source, self.candidate_source])
            for call in metadata.call_args_list:
                self.assertEqual(call.args[0], ['cargo', 'metadata', '--locked',
                                               '--no-deps', '--format-version', '1'])

    def test_paired_build_rejects_changed_or_duplicate_manifest_targets(self):
        for names in (self.names[1:], self.names[:-1],
                      (*self.names, 'new_bench'), (*self.names, 'mel')):
            with self.subTest(names=names), \
                 mock.patch.object(self.comparator.subprocess, 'check_output',
                                   return_value=json.dumps(self.metadata(names))), \
                 self.assertRaisesRegex(ValueError, 'benchmark target'):
                self.comparator.benchmark_build_args(self.base_source, paired=self.paired)

    def test_historical_and_shadow_build_keep_original_all_targets(self):
        with mock.patch.object(self.comparator.subprocess, 'check_output') as metadata:
            for paired, shadow in ((None, None), (self.paired, self.shadow)):
                self.assertEqual(self.comparator.benchmark_build_args(
                    self.base_source, paired=paired, shadow=shadow),
                    ['bench', '-p', 'gigastt-core', '--locked',
                     '--features', '__internals', '--no-run'])
            metadata.assert_not_called()

    def omit_tokenizer(self):
        for record in self.records.values():
            record['executables'] = [a for a in record['executables']
                                     if a['target'] != 'tokenizer']

    def test_paired_rejects_missing_extra_or_duplicate_physical_artifacts(self):
        self.omit_tokenizer()
        for problem in ('duplicate', 'tokenizer', 'new_bench', 'missing', 'mismatch'):
            with self.subTest(problem=problem):
                originals = [record['executables'][:] for record in self.records.values()]
                for label, record in self.records.items():
                    if problem == 'duplicate':
                        record['executables'].append(record['executables'][0])
                    elif problem == 'missing' or (problem == 'mismatch' and label == 'base'):
                        record['executables'].pop()
                    elif problem != 'mismatch':
                        record['executables'].append({'target': problem, 'kind': ['bench'],
                                                      'path': str(self.root / problem)})
                with mock.patch.object(self.comparator, 'measure_pair') as pair, \
                     mock.patch.object(self.comparator, 'measure_paired_tokenizer') as paired, \
                     self.assertRaisesRegex(ValueError, 'benchmark target'):
                    self.route(paired=self.paired)
                pair.assert_not_called()
                paired.assert_not_called()
                for record, original in zip(self.records.values(), originals):
                    record['executables'] = original

    def test_shadow_and_historical_reject_missing_legacy_artifact(self):
        self.omit_tokenizer()
        for paired, shadow in ((None, None), (self.paired, self.shadow)):
            with self.assertRaisesRegex(ValueError, 'tokenizer'):
                self.route(paired=paired, shadow=shadow)

    def route(self, paired=None, shadow=None):
        self.comparator.measure_benchmarks(
            self.records, self.base_source, self.candidate_source,
            self.reports, paired=paired, shadow=shadow)

    def test_paired_route_keeps_every_non_tokenizer_target_and_no_legacy_gate(self):
        self.omit_tokenizer()
        with mock.patch.object(self.comparator, 'measure_pair') as pair, \
             mock.patch.object(self.comparator, 'measure_paired_tokenizer', create=True) as paired:
            self.route(paired=self.paired)
            self.assertEqual(pair.call_count, 7)
            self.assertEqual([Path(c.args[0][0]).name for c in pair.call_args_list],
                             sorted(set(self.names) - {'tokenizer'}))
            for call in pair.call_args_list:
                self.assertEqual(call.args[2], self.reports)
                self.assertEqual(call.args[0][1], self.base_source)
                self.assertEqual(call.args[1][1], self.candidate_source)
            paired.assert_called_once_with(
                self.base, self.candidate, self.paired,
                base_source=self.base_source, candidate_source=self.candidate_source,
                base_target=Path(self.records['base']['target_dir']),
                candidate_target=Path(self.records['candidate']['target_dir']))

    def test_explicit_shadow_keeps_legacy_tokenizer_reports_separate(self):
        with mock.patch.object(self.comparator, 'measure_pair') as pair, \
             mock.patch.object(self.comparator, 'measure_paired_tokenizer', create=True):
            self.route(paired=self.paired, shadow=self.shadow)
            tokenizer_calls = [c for c in pair.call_args_list
                               if Path(c.args[0][0]).name == 'tokenizer']
            self.assertEqual(len(tokenizer_calls), 3)
            self.assertEqual([c.args[2] for c in tokenizer_calls],
                             [self.shadow, self.shadow/'order-check'/'reverse',
                              self.shadow/'order-check'/'control'])

    def test_failed_paired_measurement_is_not_retried_by_legacy_route(self):
        self.omit_tokenizer()
        with mock.patch.object(self.comparator, 'measure_pair') as pair, \
             mock.patch.object(self.comparator, 'measure_paired_tokenizer', create=True,
                               side_effect=ValueError('bad paired data')):
            with self.assertRaisesRegex(ValueError, 'bad paired data'):
                self.route(paired=self.paired)
            self.assertEqual(pair.call_count, 7)

    def test_historical_route_preserves_original_tokenizer_and_other_targets(self):
        with mock.patch.object(self.comparator, 'measure_pair') as pair, \
             mock.patch.object(self.comparator, 'measure_paired_tokenizer', create=True) as paired:
            self.route()
            self.assertEqual(pair.call_count, 10)
            self.assertEqual([c.args[2] for c in pair.call_args_list[:3]],
                             [self.reports, self.reports/'order-check'/'reverse',
                              self.reports/'order-check'/'control'])
            paired.assert_not_called()
    def test_measurement_directories_must_be_empty_and_nonoverlapping(self):
        self.comparator.separate_empty_directories(self.reports, self.paired, self.shadow)
        for dirs in ((self.reports, self.reports),
                     (self.reports, self.reports/'nested'),
                     (self.reports, self.root)):
            with self.subTest(dirs=dirs), self.assertRaises(ValueError):
                self.comparator.separate_empty_directories(*dirs)
        self.paired.mkdir()
        (self.paired/'prior.json').write_text('stale report')
        with self.assertRaisesRegex(ValueError, 'empty'):
            self.comparator.separate_empty_directories(self.reports, self.paired)

    def test_real_detached_worktree_routing_and_post_measurement_hash_guard(self):
        repository = self.root / 'checkout'
        repository.mkdir()
        def git(*args, cwd=repository):
            return subprocess.check_output(['git', *args], cwd=cwd, text=True).strip()
        git('init', '-q')
        git('config', 'user.email', 'test@example.invalid')
        git('config', 'user.name', 'Test')
        tracked = repository / 'input.txt'
        tracked.write_text('base')
        git('add', 'input.txt')
        git('commit', '-qm', 'base')
        base = git('rev-parse', 'HEAD')
        tracked.write_text('candidate')
        git('commit', '-qam', 'candidate')
        candidate = git('rev-parse', 'HEAD')
        # The actual checkout must not be used as the candidate overlay source.
        tracked.write_text('untouched working-copy sentinel')
        role_sources = []
        records = {}

        def fake_build(source, target, args, log):
            self.assertNotEqual(source, repository)
            self.assertEqual(git('status', '--porcelain', cwd=source), '')
            self.assertEqual(args, ['bench', '-p', 'gigastt-core', '--locked',
                                    '--features', '__internals', '--no-run',
                                    *[arg for name in sorted(set(self.names)-{'tokenizer'})
                                      for arg in ('--bench', name)]])
            revision = git('rev-parse', 'HEAD', cwd=source)
            role_sources.append((source, revision))
            target.mkdir(parents=True)
            artifacts = []
            for name in sorted(set(self.names)-{'tokenizer'}):
                artifact = target / name
                contents = (revision+name).encode()
                artifact.write_bytes(contents)
                artifacts.append({'path': str(artifact), 'target': name, 'kind': ['bench'],
                                  'sha256': hashlib.sha256(contents).hexdigest()})
            record = {'source_revision': revision, 'target_dir': str(target),
                      'executables': artifacts}
            records[revision] = record
            return record

        def changed_after_paired(expected_base, expected_candidate, output, **role_paths):
            self.assertEqual((expected_base, expected_candidate), (base, candidate))
            self.assertEqual(role_paths['base_source'], role_sources[0][0])
            self.assertEqual(role_paths['candidate_source'], role_sources[1][0])
            self.assertEqual(output, self.paired)
            # Demonstrate that changing an earlier Criterion executable during
            # the paired step cannot escape the final provenance check.
            Path(records[candidate]['executables'][0]['path']).write_bytes(b'changed')

        argv = ['compare-benchmark-revisions.py', '--base', base,
                '--tokenizer-paired-dir', str(self.paired)]
        with mock.patch.object(self.comparator, 'ROOT', repository), \
             mock.patch.object(self.comparator, 'declared_benchmark_targets',
                               return_value=set(self.names)), \
             mock.patch.object(self.comparator, 'build', side_effect=fake_build), \
             mock.patch.object(self.comparator, 'measure_pair') as pair, \
             mock.patch.object(self.comparator, 'measure_paired_tokenizer',
                               side_effect=changed_after_paired), \
             mock.patch.dict(os.environ, {'CRITERION_HOME': str(self.reports)}), \
             mock.patch.object(sys, 'argv', argv):
            with self.assertRaisesRegex(ValueError, 'changed after provenance'):
                self.comparator.main()
            self.assertEqual(pair.call_count, 7)
        self.assertEqual([revision for _,revision in role_sources], [base, candidate])
        self.assertTrue(all(not source.exists() for source,_ in role_sources))
        self.assertEqual(tracked.read_text(), 'untouched working-copy sentinel')
        self.assertEqual(git('worktree', 'list', '--porcelain').count('worktree '), 1)


if __name__ == '__main__':
    unittest.main()
