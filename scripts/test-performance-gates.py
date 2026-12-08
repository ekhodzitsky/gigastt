#!/usr/bin/env python3
"""Model-free regression tests for fail-closed performance and release checks."""
import importlib.util
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

spec = importlib.util.spec_from_file_location('gates', Path(__file__).with_name('performance-gates.py'))
gates = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gates)


class CriterionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.write('mel/main/estimates.json', {'mean': {'point_estimate': 100.0}})
        self.write('mel/new/estimates.json', {'mean': {'point_estimate': 101.0}})
        self.change(0.0)

    def write(self, path, data):
        path = self.root / path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))

    def change(self, lower):
        self.write('mel/change/estimates.json', {'mean': {'confidence_interval': {
            'lower_bound': lower, 'upper_bound': max(lower, 0.03)}}})

    def test_normal_measurement_passes(self):
        self.assertEqual(gates.check_criterion(self.root), 1)

    def test_regression_fails(self):
        self.change(0.06)
        with self.assertRaises(ValueError):
            gates.check_criterion(self.root)

    def test_missing_and_invalid_measurements_fail(self):
        for path in ['mel/main/estimates.json', 'mel/new/estimates.json', 'mel/change/estimates.json']:
            with self.subTest(path=path):
                file = self.root / path
                original = file.read_text()
                file.unlink()
                with self.assertRaises(ValueError):
                    gates.check_criterion(self.root)
                file.write_text(original)
        for value in [float('nan'), float('inf'), -1.0, 0.0, True]:
            with self.subTest(value=value):
                self.write('mel/new/estimates.json', {'mean': {'point_estimate': value}})
                with self.assertRaises(ValueError):
                    gates.check_criterion(self.root)

    def test_empty_report_fails(self):
        with self.assertRaises(ValueError):
            gates.check_criterion(self.root / 'absent')

    def test_new_benchmark_without_baseline_fails(self):
        self.write('speaker/new/estimates.json', {'mean': {'point_estimate': 1.0}})
        with self.assertRaises(ValueError):
            gates.check_criterion(self.root)

    def test_nonfinite_confidence_bounds_fail(self):
        self.change(float('nan'))
        with self.assertRaises(ValueError):
            gates.check_criterion(self.root)


    def order_interval(self, pair, lower, upper):
        report = f'order-check/{pair}/tokenizer_decode/decode_64_ids'
        for version in ('main', 'new'):
            self.write(f'{report}/{version}/estimates.json', {'mean': {'point_estimate': 100.0}})
        self.write(f'{report}/change/estimates.json', {'mean': {'confidence_interval': {
            'lower_bound': lower, 'upper_bound': upper}}})

    def test_tokenizer_order_requires_complete_stable_control(self):
        self.order_interval('reverse', -0.03, 0.01)
        with self.assertRaises(ValueError):
            gates.check_tokenizer_order(self.root)
        self.order_interval('control', -0.05, 0.05)
        gates.check_tokenizer_order(self.root)
        self.order_interval('control', -0.0587, -0.0458)
        with self.assertRaisesRegex(ValueError, 'unstable'):
            gates.check_tokenizer_order(self.root)

    def test_reverse_order_is_inverted_into_candidate_coordinates(self):
        self.order_interval('control', -0.01, 0.01)
        self.order_interval('reverse', -0.07, -0.06)
        with self.assertRaisesRegex(ValueError, 'regression'):
            gates.check_tokenizer_order(self.root)
        self.order_interval('reverse', 0.06, 0.08)
        gates.check_tokenizer_order(self.root)

    def test_order_pair_does_not_replace_primary_gate(self):
        self.order_interval('reverse', -0.1, -0.08)
        self.order_interval('control', -0.01, 0.01)
        self.assertEqual(gates.check_criterion(self.root), 1)
        self.change(0.06)
        with self.assertRaisesRegex(ValueError, 'regressions'):
            gates.check_criterion(self.root)


class PairedCriterionTests(unittest.TestCase):
    BASE = 'a' * 40
    CANDIDATE = 'b' * 40
    REQUIRED = (
        'decode_audio/g711_alaw_wav_8k', 'decode_audio/g711_mulaw_wav_8k',
        'decode_audio/g722_wav_3s', 'decode_audio/pcm16_wav_3s',
        'decode_telephony_raw/raw_g722_3s', 'decode_telephony_raw/raw_pcmu_8k',
        'mel_spectrogram/1s_16khz', 'mel_spectrogram/1s_16khz_reused',
        'mel_spectrogram/5s_16khz', 'mel_spectrogram/5s_16khz_reused',
        'resample/48k_to_16k_1s', 'resample/8k_to_16k_1s',
    )

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'criterion'
        self.paired = Path(self.temp.name) / 'tokenizer-paired'
        self.paired.mkdir()
        source_tree = mock.patch.object(gates, 'benchmark_source_tree',
                                        side_effect=lambda revision: revision, create=True)
        source_tree.start()
        self.addCleanup(source_tree.stop)
        for name in self.REQUIRED:
            self.write_comparison(name)
        records = {}
        for side, revision in [('base', self.BASE), ('candidate', self.CANDIDATE)]:
            target = self.root.parent / 'benchmark-builds' / side / revision
            artifacts = []
            for name in ('tokenizer', 'ctc_beam', 'decode', 'file_scheduling',
                         'mel', 'raw_telephony', 'resample', 'transcript_snapshot'):
                binary = target / name
                binary.parent.mkdir(parents=True, exist_ok=True)
                binary.write_bytes((side + name).encode())
                artifacts.append({'path': str(binary), 'target': name, 'kind': ['bench'],
                                  'sha256': hashlib.sha256(binary.read_bytes()).hexdigest()})
            records[side] = {'source_revision': revision, 'source_tree': revision, 'target_dir': str(target),
                             'tracked_diff_sha256': hashlib.sha256(b'').hexdigest(),
                             'executables': artifacts}
        self.provenance = self.root / 'build-provenance.json'
        self.provenance.write_text(json.dumps(records))

    def write_comparison(self, name, lower=0.01):
        for version in ('main', 'new', 'change'):
            path = self.root / name / version / 'estimates.json'
            path.parent.mkdir(parents=True, exist_ok=True)
            value = ({'mean': {'confidence_interval': {'lower_bound': lower,
                                                      'upper_bound': max(lower, 0.03)}}}
                     if version == 'change' else {'mean': {'point_estimate': 100.0}})
            path.write_text(json.dumps(value))

    def check(self, *, retained_only=False):
        return gates.check_paired_criterion(self.root, self.paired,
                                            self.BASE, self.CANDIDATE,
                                            retained_only=retained_only)

    def omit_legacy_tokenizer(self):
        data = json.loads(self.provenance.read_text())
        for record in data.values():
            record['executables'] = [a for a in record['executables']
                                     if a['target'] != 'tokenizer']
        self.provenance.write_text(json.dumps(data))
        return data

    def test_retained_only_requires_explicit_mode_and_paired_validation(self):
        self.omit_legacy_tokenizer()
        with mock.patch.object(gates, 'validate_paired_tokenizer') as validate:
            with self.assertRaisesRegex(ValueError, 'missing.*tokenizer'):
                self.check()
            validate.assert_not_called()
            self.assertEqual(self.check(retained_only=True), len(self.REQUIRED) + 2)
            validate.assert_called_once_with(self.paired, self.BASE, self.CANDIDATE)
        with mock.patch.object(gates, 'validate_paired_tokenizer',
                               side_effect=ValueError('invalid paired proof')):
            with self.assertRaisesRegex(ValueError, 'invalid paired proof'):
                self.check(retained_only=True)

    def test_retained_only_rejects_missing_extra_or_ambiguous_artifacts(self):
        original = self.omit_legacy_tokenizer()
        for changed in ('missing', 'extra-tokenizer', 'extra-bench', 'duplicate',
                        'aliased-path', 'wrong-kind', 'mismatch'):
            with self.subTest(changed=changed), mock.patch.object(
                    gates, 'validate_paired_tokenizer') as validate:
                data = json.loads(json.dumps(original))
                for side, record in data.items():
                    artifacts = record['executables']
                    if changed == 'missing' or changed == 'mismatch' and side == 'base':
                        artifacts.pop()
                    elif changed in ('extra-tokenizer', 'extra-bench'):
                        name = 'tokenizer' if changed == 'extra-tokenizer' else 'extra'
                        binary = Path(record['target_dir']) / name
                        binary.write_bytes(b'extra')
                        artifacts.append({'path': str(binary), 'target': name, 'kind': ['bench'],
                                          'sha256': hashlib.sha256(binary.read_bytes()).hexdigest()})
                    elif changed == 'duplicate':
                        artifacts.append(artifacts[0])
                    elif changed == 'aliased-path':
                        artifacts[1]['path'] = artifacts[0]['path']
                        artifacts[1]['sha256'] = artifacts[0]['sha256']
                    elif changed == 'wrong-kind':
                        artifacts.append({**artifacts[0], 'kind': ['bin']})
                self.provenance.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    self.check(retained_only=True)
                validate.assert_not_called()

    def test_archived_full_inventory_remains_valid_only_in_legacy_build_mode(self):
        with mock.patch.object(gates, 'validate_paired_tokenizer') as validate:
            self.assertEqual(self.check(), len(self.REQUIRED) + 2)
            validate.assert_called_once()
            validate.reset_mock()
            with self.assertRaisesRegex(ValueError, 'unexpected.*tokenizer'):
                self.check(retained_only=True)
            validate.assert_not_called()


    def test_paired_gate_requires_all_existing_non_tokenizer_paths(self):
        with mock.patch.object(gates, 'validate_paired_tokenizer', create=True) as validate:
            self.assertEqual(self.check(), len(self.REQUIRED) + 2)
            validate.assert_called_once_with(self.paired, self.BASE, self.CANDIDATE)
            validate.reset_mock()
            # Losing the same measurement from both revisions must fail closed.
            for version in ('main', 'new', 'change'):
                (self.root / self.REQUIRED[0] / version / 'estimates.json').unlink()
            with self.assertRaisesRegex(ValueError, 'missing'):
                self.check()
            validate.assert_not_called()

    def test_non_tokenizer_regression_is_never_overridden(self):
        self.write_comparison(self.REQUIRED[0], lower=0.050001)
        with mock.patch.object(gates, 'validate_paired_tokenizer', create=True) as validate:
            with self.assertRaisesRegex(ValueError, 'regressions'):
                self.check()
            validate.assert_not_called()

    def test_invalid_paired_report_never_falls_back(self):
        with mock.patch.object(gates, 'validate_paired_tokenizer', create=True,
                               side_effect=ValueError('invalid paired measurement')):
            with self.assertRaisesRegex(ValueError, 'invalid paired measurement'):
                self.check()

    def test_legacy_tokenizer_results_cannot_mix_into_new_gate(self):
        for name in ('tokenizer_decode/decode_64_ids',
                     'order-check/control/tokenizer_decode/decode_64_ids'):
            with self.subTest(name=name), mock.patch.object(
                    gates, 'validate_paired_tokenizer', create=True) as validate:
                self.write_comparison(name)
                with self.assertRaisesRegex(ValueError, 'legacy tokenizer'):
                    self.check()
                validate.assert_not_called()
                for version in ('main', 'new', 'change'):
                    (self.root / name / version / 'estimates.json').unlink()

    def test_missing_or_changed_non_tokenizer_provenance_fails(self):
        original = self.provenance.read_text()
        with mock.patch.object(gates, 'validate_paired_tokenizer', create=True) as validate:
            for changed in ('missing', 'foreign_revision', 'wrong_tree', 'changed_binary', 'missing_target'):
                with self.subTest(changed=changed):
                    data = json.loads(original)
                    if changed == 'missing':
                        self.provenance.unlink()
                    else:
                        if changed == 'foreign_revision':
                            data['base']['source_revision'] = 'c' * 40
                        elif changed == 'wrong_tree':
                            data['base']['source_tree'] = 'c' * 40
                        elif changed == 'changed_binary':
                            data['candidate']['executables'][0]['sha256'] = '0' * 64
                        else:
                            data['base']['executables'].pop()
                        self.provenance.write_text(json.dumps(data))
                    with self.assertRaises(ValueError):
                        self.check()
                    validate.assert_not_called()
                    self.provenance.write_text(original)

    def test_invalid_revision_and_nested_measurement_directories_fail(self):
        with mock.patch.object(gates, 'validate_paired_tokenizer', create=True) as validate:
            for base,candidate,paired in [('a'*39, self.CANDIDATE, self.paired),
                                           (self.BASE, self.BASE, self.paired),
                                           (self.BASE, self.CANDIDATE, self.root / 'paired')]:
                with self.subTest(base=base, paired=paired), self.assertRaises(ValueError):
                    gates.check_paired_criterion(self.root, paired, base, candidate)
            validate.assert_not_called()

class ReleaseTests(unittest.TestCase):
    def run_record(self, **kw):
        return {'id': 10, 'head_sha': 'a' * 40, 'event': 'push', 'head_branch': 'main',
                'status': 'completed', 'conclusion': 'success', **kw}

    def jobs(self):
        return [{'name': name, 'conclusion': 'success'} for name in gates.REQUIRED_JOBS]

    def test_only_successful_main_ci_for_exact_commit_is_accepted(self):
        self.assertEqual(gates.check_release([self.run_record()], self.jobs(), 'a' * 40), 10)
        for change in [{'head_sha': 'b' * 40}, {'event': 'pull_request'}, {'head_branch': 'branch'},
                       {'status': 'in_progress'}, {'conclusion': 'failure'}, {'conclusion': 'cancelled'}]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                gates.check_release([self.run_record(**change)], self.jobs(), 'a' * 40)

    def test_latest_failed_run_cannot_reuse_older_green(self):
        with self.assertRaises(ValueError):
            gates.check_release([self.run_record(), self.run_record(id=11, conclusion='failure')],
                                self.jobs(), 'a' * 40)

    def test_manual_main_ci_is_accepted_and_latest_failure_still_blocks(self):
        manual = self.run_record(id=11, event='workflow_dispatch')
        self.assertEqual(gates.check_release([manual], self.jobs(), 'a' * 40), 11)
        with self.assertRaises(ValueError):
            gates.check_release([self.run_record(), {**manual, 'conclusion': 'failure'}],
                                self.jobs(), 'a' * 40)
        with self.assertRaises(ValueError):
            gates.check_release([{**manual, 'head_branch': 'topic'}], self.jobs(), 'a' * 40)

    def test_missing_or_skipped_gate_fails(self):
        with self.assertRaises(ValueError):
            gates.check_release([], self.jobs(), 'a' * 40)
        with self.assertRaises(ValueError):
            gates.check_release([self.run_record()], self.jobs()[:-1], 'a' * 40)
        jobs = self.jobs()
        jobs[-1]['conclusion'] = 'skipped'
        with self.assertRaises(ValueError):
            gates.check_release([self.run_record()], jobs, 'a' * 40)


class SpeakerRevisionTests(unittest.TestCase):
    def report(self):
        sample = {'model_sha256': 'a' * 64, 'fixture_sha256': ['b' * 64] * 3,
                  'pool_size': 4, 'logical_cpus': 4,
                  'load_seconds': 0.2, 'embedding_seconds': 0.6,
                  'offline_seconds': 1.0, 'streaming_seconds': 1.0,
                  'rss_kib': 200000, 'peak_rss_kib': 210000,
                  'embeddings': [[1.0] * 256 for _ in range(3)],
                  'offline_turns': [[0.0, 1.0, 0]], 'streaming_turns': [[0.0, 1.0, 0]]}
        return {'base': [copy.deepcopy(sample) for _ in range(7)],
                'candidate': [copy.deepcopy(sample) for _ in range(7)]}

    def test_matching_revisions_pass(self):
        ratios = gates.check_speaker_revisions(self.report())
        self.assertTrue(all(value == 1.0 for value in ratios.values()))

    def test_latency_load_and_memory_regressions_fail(self):
        for metric in ['embedding_seconds', 'offline_seconds', 'streaming_seconds',
                       'load_seconds', 'rss_kib', 'peak_rss_kib']:
            with self.subTest(metric=metric):
                report = self.report()
                for sample in report['candidate']:
                    sample[metric] *= 1.3
                with self.assertRaises(ValueError):
                    gates.check_speaker_revisions(report)

    def test_missing_or_invalid_measurements_fail(self):
        for metric in ['embedding_seconds', 'load_seconds', 'rss_kib', 'peak_rss_kib']:
            for value in [0, -1, True, float('nan'), float('inf'), None]:
                with self.subTest(metric=metric, value=value):
                    report = self.report()
                    report['candidate'][0][metric] = value
                    with self.assertRaises(ValueError):
                        gates.check_speaker_revisions(report)
        report = self.report()
        report['candidate'].pop()
        with self.assertRaises(ValueError):
            gates.check_speaker_revisions(report)

    def test_quality_and_protocol_changes_fail(self):
        for metric, value in [('model_sha256', 'c' * 64), ('fixture_sha256', []),
                              ('pool_size', 1), ('logical_cpus', 2),
                              ('embeddings', []), ('offline_turns', []),
                              ('streaming_turns', [[0.0, 1.0, 1]])]:
            with self.subTest(metric=metric):
                report = self.report()
                report['candidate'][0][metric] = value
                with self.assertRaises(ValueError):
                    gates.check_speaker_revisions(report)
        report = self.report()
        report['candidate'][0]['embeddings'][0][0] += 0.01
        with self.assertRaises(ValueError):
            gates.check_speaker_revisions(report)


if __name__ == '__main__':
    unittest.main()
