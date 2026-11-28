#!/usr/bin/env python3
"""Local Git fixtures; never contact GitHub or publish release artifacts."""
import os
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

SCRIPT = Path(__file__).with_name('resolve-release.py').resolve()


class ReleaseSourceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.repo = self.root / 'source'
        self.repo.mkdir()
        self.git('init', '-q')
        self.git('config', 'user.email', 'release-test@example.invalid')
        self.git('config', 'user.name', 'Release test')
        self.write_version('2.22.0')
        self.release = self.git('rev-parse', 'HEAD')
        self.git('tag', '-a', 'v2.22.0', '-m', 'Release')
        self.write_version('2.23.0')
        self.dispatch = self.git('rev-parse', 'HEAD')
        self.checkout = self.root / 'checkout'
        subprocess.run(['git', 'clone', '-q', str(self.repo), str(self.checkout)], check=True)
        self.output = self.root / 'outputs'

    def git(self, *args):
        return subprocess.check_output(['git', '-C', str(self.repo), *args], text=True).strip()

    def write_version(self, version, member=None):
        (self.repo / 'Cargo.toml').write_text(f'[workspace]\nmembers=["crate"]\n[workspace.package]\nversion="{version}"\n')
        (self.repo / 'crate').mkdir(exist_ok=True)
        field = f'version="{member}"' if member else 'version.workspace=true'
        (self.repo / 'crate/Cargo.toml').write_text(f'[package]\nname="example"\n{field}\n')
        self.git('add', '.')
        self.git('commit', '-qm', 'Version fixture')

    def run_resolver(self, tag, **github):
        return subprocess.run(['python3', str(SCRIPT)], cwd=self.checkout,
                              env={**os.environ, 'RELEASE_TAG': tag, 'GITHUB_OUTPUT': str(self.output),
                                   'RELEASE_METADATA_PATH': str(self.root / 'metadata.json'),
                                   'GITHUB_SERVER_URL': 'https://github.com', 'GITHUB_REPOSITORY': 'example/repo',
                                   'GITHUB_WORKFLOW_REF': 'example/repo/.github/workflows/release.yml@refs/heads/main',
                                   'GITHUB_REF': 'refs/heads/main', 'GITHUB_SHA': self.dispatch,
                                   'GITHUB_RUN_ID': '123', 'GITHUB_RUN_ATTEMPT': '2',
                                   'GITHUB_REPOSITORY_ID': '1234', 'GITHUB_REPOSITORY_OWNER_ID': '5678',
                                   'RUNNER_ENVIRONMENT': 'github-hosted',
                                   'GITHUB_EVENT_NAME': 'workflow_dispatch', **github},
                              text=True, capture_output=True)

    def test_manual_dispatch_uses_annotated_tag_not_workflow_head(self):
        result = self.run_resolver('v2.22.0')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f'commit={self.release}\n', self.output.read_text())
        metadata = json.loads((self.root / 'metadata.json').read_text())
        self.assertEqual(metadata, {'schema': 1, 'tag': 'v2.22.0', 'commit': self.release,
                                   'repository': 'example/repo', 'run_id': 123, 'run_attempt': 2})
        outputs = dict(line.split('=', 1) for line in self.output.read_text().splitlines())
        self.assertEqual(outputs['prerelease'], 'false')
        predicate = json.loads(outputs['predicate'])
        self.assertEqual(predicate['buildDefinition']['externalParameters']['inputs'], {'tag': 'v2.22.0'})
        self.assertEqual(predicate['buildDefinition']['internalParameters']['github'], {
            'event_name': 'workflow_dispatch', 'repository_id': '1234',
            'repository_owner_id': '5678', 'runner_environment': 'github-hosted',
        })
        dependencies = predicate['buildDefinition']['resolvedDependencies']
        self.assertEqual(dependencies[0]['digest']['gitCommit'], self.dispatch)
        self.assertEqual(dependencies[1]['digest']['gitCommit'], self.release)
        self.assertTrue(dependencies[1]['uri'].endswith('@refs/tags/v2.22.0'))
        self.assertTrue(predicate['runDetails']['metadata']['invocationId'].endswith('/123/attempts/2'))

    def test_push_resolves_same_commit_and_records_tag_invocation(self):
        result = self.run_resolver('v2.22.0', GITHUB_REF='refs/tags/v2.22.0', GITHUB_SHA=self.release, GITHUB_EVENT_NAME='push',
                                   GITHUB_WORKFLOW_REF='example/repo/.github/workflows/release.yml@refs/tags/v2.22.0')
        self.assertEqual(result.returncode, 0, result.stderr)
        outputs = dict(line.split('=', 1) for line in self.output.read_text().splitlines())
        predicate = json.loads(outputs['predicate'])
        self.assertEqual(predicate['buildDefinition']['externalParameters']['workflow']['ref'], 'refs/tags/v2.22.0')
        self.assertNotIn('inputs', predicate['buildDefinition']['externalParameters'])
        self.assertEqual(outputs['commit'], self.release)
        # Moving the tag afterwards cannot change the exported checkout identity.
        self.git('tag', '-f', 'v2.22.0', self.dispatch)
        actual = subprocess.check_output(['git', 'show', outputs['commit'] + ':Cargo.toml'], cwd=self.checkout, text=True)
        self.assertIn('version="2.22.0"', actual)

    def test_prerelease_lightweight_tag_is_supported(self):
        self.write_version('2.23.0-rc.1')
        self.git('tag', 'v2.23.0-rc.1')
        result = self.run_resolver('v2.23.0-rc.1')
        self.assertEqual(result.returncode, 0, result.stderr)
        outputs = dict(line.split('=', 1) for line in self.output.read_text().splitlines())
        self.assertEqual(outputs['prerelease'], 'true')


    def combined_fixture(self, *, include_manifest=True, report_complete=True):
        marker = self.repo / 'scripts/release_v4_models.py'
        marker.parent.mkdir()
        marker.write_text('# Combined-aware tagged source fixture\n')
        server = self.repo / 'crates/gigastt/Cargo.toml'
        server.parent.mkdir(parents=True)
        server.write_text('[features]\nv4-mkl=[]\n')
        if include_manifest:
            models = self.repo / 'models';models.mkdir()
            report = {'schema': 1, 'status': 'COMPLETE_FROZEN_MATRIX_REPORT',
                      'matrix_sha256': 'a' * 64, 'private_report_sha256': 'b' * 64,
                      'planned_actual_requests': 3, 'valid_attempt_records': 3 if report_complete else 2,
                      'successful_requests': 2, 'failed_requests': 1, 'technical_rows_with_issues': 0,
                      'precision_scope': 'v4_fp32_only_legacy_int8_comparison'}
            raw = json.dumps(report).encode()
            (models / 'v4-release-benchmark.json').write_bytes(raw)
            bundles = [{'id': i} for i in ('gigaam-v4-rnnt-fp32-cpu-v1', 'gigaam-v4-ctc-fp32-cpu-v1',
                                         'gigaam-multilingual-v2-rnnt-fp32-cpu-file-v1',
                                         'gigaam-multilingual-v2-rnnt-fp32-cpu-native-v1', 'gigaam-v4-vad-fp32-cpu-v1')]
            manifest = {'schema': 1, 'application_tag': 'v2.23.0',
                        'benchmark': {'status': 'complete', 'matrix_sha256': 'a' * 64,
                                      'report_sha256': hashlib.sha256(raw).hexdigest()},
                        'bundles': bundles}
            (models / 'v4-release-manifest.json').write_text(json.dumps(manifest) + '\n')
        self.git('add', '.')
        self.git('commit', '-qm', 'Combined source fixture')
        self.git('tag', 'v2.23.0')

    def test_combined_requires_explicit_source_and_complete_receipt(self):
        self.combined_fixture()
        for tag, explicit in [('v2.22.0', 'true'), ('v2.23.0', 'false')]:
            result = self.run_resolver(tag, COMBINED_V4=explicit)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(self.output.exists())
        result = self.run_resolver('v2.23.0', COMBINED_V4='true')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('combined_v4=true\n', self.output.read_text())
        self.assertIn('v4_enabled=true\n', self.output.read_text())
        metadata = json.loads((self.root / 'metadata.json').read_text())
        self.assertTrue(metadata['combined_v4'])
        self.assertEqual(metadata['v4_manifest_sha256'], hashlib.sha256((self.repo / 'models/v4-release-manifest.json').read_bytes()).hexdigest())

    def test_combined_marker_without_receipts_fails_closed(self):
        self.combined_fixture(include_manifest=False)
        result = self.run_resolver('v2.23.0', COMBINED_V4='true')
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.output.exists())

    def test_combined_incomplete_benchmark_fails_closed(self):
        self.combined_fixture(report_complete=False)
        result = self.run_resolver('v2.23.0', COMBINED_V4='true')
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.output.exists())


    def test_future_v4_application_release_reuses_prior_model_delivery(self):
        self.combined_fixture()
        self.write_version('2.24.0')
        self.git('tag', 'v2.24.0')
        # Older v4 manifest/benchmark remains scoped to v2.23.0; a normal
        # patch release is still allowed and retains optional v4 capability.
        result = self.run_resolver('v2.24.0', COMBINED_V4='false')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('combined_v4=false\n', self.output.read_text())
        self.assertIn('v4_enabled=true\n', self.output.read_text())
        self.output.unlink()
        # Explicit future combined publication cannot reuse the old-tag receipt.
        result = self.run_resolver('v2.24.0', COMBINED_V4='true')
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.output.exists())

    def test_future_v4_ordinary_release_does_not_require_new_model_receipt(self):
        self.combined_fixture(include_manifest=False)
        self.write_version('2.24.1')
        self.git('tag', 'v2.24.1')
        result = self.run_resolver('v2.24.1', COMBINED_V4='false')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('v4_enabled=true\n', self.output.read_text())
        self.assertIn('combined_v4=false\n', self.output.read_text())

    def test_first_combined_tag_cannot_bypass_with_unsupported_source(self):
        self.git('tag', 'v2.23.0')
        result = self.run_resolver('v2.23.0', COMBINED_V4='false')
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.output.exists())

    def test_workflow_passes_resolved_prerelease_flag_to_publisher(self):
        workflow = (SCRIPT.parent.parent / '.github/workflows/release.yml').read_text()
        resolve_job, remaining_jobs = workflow.split('  resolve-release:\n', 1)[1].split('  build:\n', 1)
        self.assertIn('prerelease: ${{ steps.source.outputs.prerelease }}', resolve_job)
        release_action = remaining_jobs.split('uses: softprops/action-gh-release@', 1)[1]
        release_inputs = release_action.split('  docker-publish:', 1)[0]
        self.assertIn('prerelease: ${{ needs.resolve-release.outputs.prerelease }}', release_inputs)

    def test_missing_or_invalid_tags_emit_no_outputs(self):
        for tag in ['v2.99.0', 'main', 'v02.22.0', 'v2.22.0-01', 'v2.22.0-rc..1', 'v2.22.0+build', 'v2.22.0\ninjected=yes']:
            with self.subTest(tag=tag):
                self.assertNotEqual(self.run_resolver(tag).returncode, 0)
                self.assertFalse(self.output.exists())

    def test_workspace_version_mismatch_emits_no_outputs(self):
        self.git('tag', 'v2.24.0')
        result = self.run_resolver('v2.24.0')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('disagrees with workspace', result.stderr)
        self.assertFalse(self.output.exists())

    def test_explicit_member_version_mismatch_emits_no_outputs(self):
        self.write_version('2.24.0', member='2.23.0')
        self.git('tag', 'v2.24.0')
        result = self.run_resolver('v2.24.0')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('crate version', result.stderr)
        self.assertFalse(self.output.exists())


if __name__ == '__main__':
    unittest.main()
