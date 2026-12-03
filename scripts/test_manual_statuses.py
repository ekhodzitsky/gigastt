"""Manual jobs must report real, fail-closed commit statuses for protected PRs."""
import importlib.util
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    'manual_statuses', Path(__file__).with_name('manual-statuses.py'))
statuses = importlib.util.module_from_spec(spec)
spec.loader.exec_module(statuses)


class ManualStatusTests(unittest.TestCase):
    def test_start_marks_all_required_contexts_pending(self):
        self.assertEqual(statuses.updates('ci', None), {
            'Format': 'pending', 'Clippy': 'pending',
            'Unit Tests': 'pending', 'Model smoke': 'pending',
        })

    def test_only_successful_jobs_report_success(self):
        needs = {'fmt': {'result': 'success'}, 'clippy': {'result': 'failure'},
                 'unit-tests': {'result': 'cancelled'}, 'model-smoke': {'result': 'skipped'}}
        self.assertEqual(statuses.updates('ci', needs), {
            'Format': 'success', 'Clippy': 'failure',
            'Unit Tests': 'failure', 'Model smoke': 'failure',
        })

    def test_missing_or_unknown_results_fail_closed(self):
        for needs in [{}, {'public-content': {}},
                      {'public-content': {'result': 'neutral'}}]:
            self.assertEqual(statuses.updates('publication', needs),
                             {'Public content': 'failure'})

    def test_scoped_updates_report_only_their_own_terminal_jobs(self):
        needs = {'status-start': {'result': 'success'}, 'fmt': {'result': 'success'},
                 'clippy': {'result': 'failure'}, 'unit-tests': {'result': 'cancelled'},
                 'model-smoke': {'result': 'success'}}
        self.assertEqual(statuses.updates('ci-quick', needs), {
            'Format': 'success', 'Clippy': 'failure', 'Unit Tests': 'failure',
        })
        self.assertEqual(statuses.updates('ci-model', needs), {'Model smoke': 'success'})

    def test_scoped_updates_fail_closed_without_successful_initialization(self):
        for initial in ({}, {'status-start': {'result': 'failure'}},
                        {'status-start': {'result': 'cancelled'}},
                        {'status-start': {'result': 'skipped'}}):
            needs = {**initial, **{job: {'result': 'success'}
                                   for job in ('fmt', 'clippy', 'unit-tests', 'model-smoke')}}
            with self.subTest(initial=initial):
                self.assertEqual(statuses.updates('ci-quick', needs), {
                    'Format': 'failure', 'Clippy': 'failure', 'Unit Tests': 'failure',
                })
                self.assertEqual(statuses.updates('ci-model', needs), {'Model smoke': 'failure'})

    def test_partial_reruns_do_not_overwrite_unrelated_commit_statuses(self):
        head = 'a' * 40
        repo = 'example/gigastt'
        environment = {'GITHUB_SHA': head, 'GITHUB_REPOSITORY': repo, 'GITHUB_RUN_ID': '1234',
                       'GITHUB_RUN_ATTEMPT': '2', 'GITHUB_SERVER_URL': 'https://github.com'}
        attempts = [
            ('ci-model', {'model-smoke': {'result': 'success'}}, {'Model smoke': 'success'}),
            ('ci-quick', {'fmt': {'result': 'success'}, 'clippy': {'result': 'skipped'}},
             {'Format': 'success', 'Clippy': 'failure', 'Unit Tests': 'failure'}),
            ('ci-model', {}, {'Model smoke': 'failure'}),
        ]
        for scope, jobs, expected in attempts:
            needs = {'status-start': {'result': 'success'}, **jobs}
            with self.subTest(scope=scope, jobs=jobs):
                with (
                    patch.object(sys, 'argv', ['manual-statuses.py', scope]),
                    patch.dict(statuses.os.environ, {**environment, 'JOB_RESULTS': json.dumps(needs)}),
                    patch.object(statuses.subprocess, 'run') as post,
                    patch('builtins.print'),
                ):
                    statuses.main()
                payloads = [json.loads(call.kwargs['input']) for call in post.call_args_list]
                self.assertEqual(len(payloads), len(expected))
                self.assertEqual({payload['context']: payload['state'] for payload in payloads}, expected)
                for call, payload in zip(post.call_args_list, payloads):
                    self.assertEqual(call.args[0], [
                        'gh', 'api', '--method', 'POST', f'repos/{repo}/statuses/{head}', '--input', '-',
                    ])
                    self.assertEqual(payload['target_url'], f'https://github.com/{repo}/actions/runs/1234')

    def test_publication_success_and_unknown_group(self):
        self.assertEqual(statuses.updates('publication', {
            'public-content': {'result': 'success'}}), {'Public content': 'success'})
        with self.assertRaises(ValueError):
            statuses.updates('other', None)


if __name__ == '__main__':
    unittest.main()
