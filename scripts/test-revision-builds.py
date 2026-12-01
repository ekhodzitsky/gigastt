#!/usr/bin/env python3
"""Revision comparisons must execute their own Cargo artifacts, without models."""
import hashlib
import importlib.util
import json
import os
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
        self.assertIn('performance-gates.py criterion-paired', bench)
        self.assertIn('--tokenizer-paired-dir target/tokenizer-paired', bench)
        self.assertIn('target/criterion target/tokenizer-paired', bench)
        self.assertNotIn('performance-gates.py criterion target/criterion', bench)
        self.assertIn('RUSTUP_TOOLCHAIN: 1.100.1-x86_64-unknown-linux-gnu', bench)
        self.assertIn('toolchain: 1.100.1', bench)
        compare = bench.split('- name: Compare independently built revisions', 1)[1]
        compare, gate = compare.split('- name: Require complete measurements and reject regressions', 1)
        gate = gate.split('- name: Collect paired Criterion pilot evidence', 1)[0]
        self.assertIn('args=(--base "$BASE_SHA" --tokenizer-paired-dir target/tokenizer-paired)',
                      compare)
        self.assertIn('if [[ "$MEASUREMENT_PILOT" == "true" ]]; then', compare)
        self.assertIn('args+=(--tokenizer-shadow-dir target/tokenizer-shadow)', compare)
        self.assertNotRegex(compare, r'(?m)^\s*(?:if|continue-on-error):')
        self.assertNotRegex(gate, r'(?m)^\s*(?:if|continue-on-error):')
        self.assertIn('--base "$BASE_SHA" --candidate "$GITHUB_SHA"', gate)
        self.assertIn('name: tokenizer-paired-report', bench)
        self.assertIn('path: target/tokenizer-paired/', bench)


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

    def route(self, paired=None, shadow=None):
        self.comparator.measure_benchmarks(
            self.records, self.base_source, self.candidate_source,
            self.reports, paired=paired, shadow=shadow)

    def test_paired_route_keeps_every_non_tokenizer_target_and_no_legacy_gate(self):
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
                                    '--features', '__internals', '--no-run'])
            revision = git('rev-parse', 'HEAD', cwd=source)
            role_sources.append((source, revision))
            target.mkdir(parents=True)
            artifacts = []
            for name in self.names:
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
