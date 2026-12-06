#!/usr/bin/env python3
"""Keep GitHub Actions opt-in and manual performance comparisons meaningful."""
import importlib.util
import json
import os
import sys
import textwrap
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class WorkflowPolicyTests(unittest.TestCase):
    def test_all_workflows_require_explicit_dispatch(self):
        workflows = [path for path in (ROOT / '.github/workflows').iterdir()
                     if path.suffix in {'.yml', '.yaml'}]
        self.assertTrue(workflows)
        for path in workflows:
            with self.subTest(workflow=path.name):
                block = re.search(r'^on:\n((?:[ \t].*\n|\n|#[^\n]*\n)*)', path.read_text(), re.M)
                self.assertIsNotNone(block)
                events = re.findall(r'^  ([a-z_]+):', block[1], re.M)
                self.assertEqual(events, ['workflow_dispatch'])

    def test_workflows_do_not_schedule_retired_macos_runners(self):
        for path in (ROOT / '.github/workflows').glob('*.yml'):
            with self.subTest(workflow=path.name):
                self.assertNotRegex(path.read_text(), r'(?m)^\s*(?:-\s*)?(?:runs-on|host|os):\s*[\"\']?macos-(?:13|14)(?:[\s\"\']|$|-)')

    def test_manual_ci_does_not_depend_on_automatic_event_payloads(self):
        workflow = (ROOT / '.github/workflows/ci.yml').read_text()
        self.assertNotIn('github.event.before', workflow)
        self.assertNotIn('github.event.pull_request', workflow)
        self.assertNotRegex(workflow, r"github.event_name\s*[!=]=\s*'(push|pull_request)'")
        self.assertIn('inputs.baseline_sha', workflow)
        self.assertIn('inputs.full', workflow)

    def test_actual_v4_container_check_is_explicit_opt_in(self):
        workflow = (ROOT / '.github/workflows/ci.yml').read_text()
        for name in ('v4_container', 'v4_container_ctc'):
            with self.subTest(name=name):
                option = re.search(rf'^      {name}:\n((?:        .*\n)+)', workflow, re.M)
                self.assertIsNotNone(option)
                self.assertIn('required: false', option[1])
                self.assertIn('default: false', option[1])
                self.assertIn('type: boolean', option[1])
        job = re.search(r'^  docker-v4-qualification:\n((?:    .*\n)+)', workflow, re.M)
        self.assertIsNotNone(job)
        self.assertIn('if: inputs.v4_container || inputs.v4_container_ctc', job[1])
        self.assertIn('timeout-minutes: 60', job[1])
        self.assertIn('contents: read', job[1])
        self.assertNotIn('packages: write', job[1])
        self.assertIn('bash scripts/check-v4-container.sh --ctc-only', job[1])
        self.assertRegex(job[1], r'(?m)^            bash scripts/check-v4-container.sh$')
        self.assertIn('test "${{ inputs.v4_container }}" = false || exit 2', job[1])
        self.assertIn('if [ "${{ inputs.v4_container_ctc }}" = true ]; then', job[1])


class AppleQualificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workflow = (ROOT / '.github/workflows/ios-xcframework.yml').read_text()

    def test_dispatch_mode_and_source_guard(self):
        workflow = self.workflow
        option = re.search(r'^      qualification_only:\n((?:        .*\n)+)', workflow, re.M)
        self.assertIsNotNone(option)
        self.assertIn('default: false', option[1])
        self.assertIn('type: boolean', option[1])
        tag = re.search(r'^      tag:\n((?:        .*\n)+)', workflow, re.M)
        self.assertIsNotNone(tag)
        self.assertIn('required: false', tag[1])

        step = workflow.split('      - name: Validate dispatch source and mode\n', 1)[1]
        guard = textwrap.dedent(step.split('        run: |\n', 1)[1].split('\n      - ', 1)[0])
        head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        for qualification, release_tag, sha, expected in (
            ('true', '', head, 0),
            ('false', 'v2.23.0', head, 0),
            ('false', '', head, 1),
            ('true', 'v2.23.0', head, 1),
            ('true', '', '0' * 40, 1),
            ('unknown', '', head, 1),
        ):
            with self.subTest(qualification=qualification, tag=release_tag, sha=sha):
                result = subprocess.run(
                    ['bash', '-eo', 'pipefail', '-c', guard], cwd=ROOT,
                    env={**os.environ, 'QUALIFICATION_ONLY': qualification,
                         'RELEASE_TAG': release_tag, 'GITHUB_SHA': sha},
                    capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, expected, result.stdout + result.stderr)

    def test_apple_build_and_package_deployment_targets_match(self):
        # The locked ORT 1.31.0 arm64 archives carry these minimum OS
        # versions in their Mach-O build commands.
        self.assertRegex(self.workflow, r"(?m)^  IPHONEOS_DEPLOYMENT_TARGET: '15\.1'$")
        self.assertRegex(self.workflow, r"(?m)^  MACOSX_DEPLOYMENT_TARGET: '13\.4'$")
        self.assertIn('platforms: [.macOS("13.4")]', self.workflow)
        self.assertIn('platforms: [.iOS("15.1")]', self.workflow)
        package = (ROOT / 'packaging/swift/Package.swift').read_text()
        self.assertIn('.iOS("15.1")', package)
        self.assertIn('.macOS("13.4")', package)

    def test_xcframework_builds_and_links_the_shipped_archive(self):
        for target in ('aarch64-apple-ios', 'aarch64-apple-ios-sim',
                       'x86_64-apple-ios', 'aarch64-apple-darwin'):
            with self.subTest(target=target):
                self.assertIn(
                    f'cargo rustc --release -p gigastt-ffi --target {target} --crate-type staticlib',
                    self.workflow,
                )
        smoke = self.workflow.split('      - name: Link iOS arm64 archive consumers\n', 1)[1]
        smoke = smoke.split('\n      - ', 1)[0]
        self.assertIn('gigastt_engine_new(', smoke)
        self.assertIn('gigastt_engine_free(', smoke)
        self.assertIn('-Wl,-undefined,error', smoke)
        # Apple lipo consumes all following arguments as architecture names
        # for -verify_arch, so the linked input must precede the operation.
        self.assertIn('xcrun lipo "$output" -verify_arch arm64', smoke)
        self.assertIn('arm64-apple-ios"$IPHONEOS_DEPLOYMENT_TARGET"', smoke)
        self.assertIn('arm64-apple-ios"${IPHONEOS_DEPLOYMENT_TARGET}"-simulator', smoke)
        self.assertIn('-lc++ -liconv -framework Foundation -framework CoreML', smoke)
        package = (ROOT / 'packaging/swift/Package.swift').read_text()
        for setting in ('.linkedLibrary("c++")', '.linkedLibrary("iconv")',
                        '.linkedFramework("Foundation")', '.linkedFramework("CoreML")'):
            self.assertIn(setting, package)
            self.assertIn(setting, self.workflow)

    def test_qualification_cannot_enter_publication_steps(self):
        workflow = self.workflow
        for name in (
            'Resolve publication credentials', 'Validate SWIFT_PACKAGE_TOKEN',
            'Sign zip with minisign', 'Warn on missing minisign secret',
            'Attach to release', 'Update Package.swift url/checksum',
            'Commit + push Package.swift', 'Mirror package to gigastt-swift',
            'Warn on missing SWIFT_PACKAGE_TOKEN', 'Job summary',
        ):
            with self.subTest(step=name):
                step = workflow.split(f'      - name: {name}\n', 1)[1].split('\n      - ', 1)[0]
                condition = re.search(r'^        if: (.*)$', step, re.M)
                self.assertIsNotNone(condition)
                self.assertTrue(condition[1].startswith("inputs.tag != '' && !inputs.qualification_only"))
        self.assertRegex(workflow, r"(?m)^  verify-spm:\n    if: inputs.tag != '' && !inputs.qualification_only$")
        self.assertIn('persist-credentials: ${{ !inputs.qualification_only }}', workflow)
        self.assertIn("save-if: ${{ github.ref == 'refs/heads/main' && !inputs.qualification_only }}", workflow)
        upload = workflow.split('      - name: Upload source qualification artifact\n', 1)[1]
        self.assertIn("if: inputs.qualification_only && inputs.tag == ''", upload.split('\n      - ', 1)[0])
        self.assertIn('uses: actions/upload-artifact@v4', upload.split('\n      - ', 1)[0])
        self.assertIn('if-no-files-found: error', upload.split('\n      - ', 1)[0])


class CoreMlSmokeTests(unittest.TestCase):
    def test_coreml_smoke_rejects_cpu_fallback_from_either_stream(self):
        workflow = (ROOT / '.github/workflows/ci.yml').read_text()
        step = workflow.split('      - name: CoreML runtime smoke\n', 1)[1]
        snippet = textwrap.dedent(step.split('        run: |\n', 1)[1].split('\n  build-cuda:', 1)[0])
        fallback = 'CoreML EP failed at runtime; falling back to CPU execution provider'
        cases = [
            ('expected transcript', '60000 тенге', '', '0', 0),
            ('fallback in stdout', f'{fallback}\n60000 тенге', '', '0', 1),
            ('fallback in stderr', '60000 тенге', fallback, '0', 1),
            ('missing reference text', 'other words', '', '0', 1),
            ('recognition error', '60000 тенге', '', '7', 7),
        ]
        for case, stdout, stderr, status, expected in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                binary = Path(directory) / 'target/release/gigastt'
                binary.parent.mkdir(parents=True)
                binary.write_text(
                    '#!/bin/sh\nprintf "%s\\n" "$SMOKE_STDOUT"\n'
                    'printf "%s\\n" "$SMOKE_STDERR" >&2\nexit "$SMOKE_STATUS"\n'
                )
                binary.chmod(0o755)
                result = subprocess.run(
                    ['bash', '-eo', 'pipefail', '-c', snippet], cwd=directory,
                    env={**os.environ, 'SMOKE_STDOUT': stdout, 'SMOKE_STDERR': stderr,
                         'SMOKE_STATUS': status},
                    capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, expected, result.stdout + result.stderr)


class PublicationSourceTests(unittest.TestCase):
    def run_source_guard(self, head_repo, base_repo, head_sha):
        workflow = (ROOT / '.github/workflows/publication.yml').read_text()
        snippet = textwrap.dedent(workflow.split("<<'PYCODE'\n", 1)[1].split('          PYCODE', 1)[0])
        event = {'pull_request': {
            'head': {'sha': head_sha, 'repo': {'full_name': head_repo}},
            'base': {'repo': {'full_name': base_repo}},
        }}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'event.json'
            path.write_text(json.dumps(event))
            return subprocess.run([sys.executable, '-c', snippet, str(path)],
                                  env={**os.environ, 'GITHUB_SHA': 'a' * 40,
                                       'GITHUB_REPOSITORY': 'owner/project'},
                                  capture_output=True, text=True)

    def test_accepts_exact_head_from_same_repo_or_reviewed_fork_mirror(self):
        for head_repo in ['owner/project', 'contributor/project']:
            with self.subTest(head_repo=head_repo):
                result = self.run_source_guard(head_repo, 'owner/project', 'a' * 40)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_rejects_stale_head_even_from_the_same_repository(self):
        result = self.run_source_guard('owner/project', 'owner/project', 'b' * 40)
        self.assertNotEqual(result.returncode, 0)

    def test_rejects_another_target_repository_even_with_matching_head(self):
        result = self.run_source_guard('owner/project', 'elsewhere/project', 'a' * 40)
        self.assertNotEqual(result.returncode, 0)


class BaselineTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location('baseline', ROOT / 'scripts/resolve-ci-baseline.py')
        self.baseline = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.baseline)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = Path(self.tmp.name)
        self.git('init', '-q')
        self.git('config', 'user.email', 'test@example.invalid')
        self.git('config', 'user.name', 'Test')
        self.git('commit', '--allow-empty', '-qm', 'base')
        self.base = self.git('rev-parse', 'HEAD')
        self.git('commit', '--allow-empty', '-qm', 'candidate')
        self.head = self.git('rev-parse', 'HEAD')

    def git(self, *args):
        return subprocess.check_output(['git', *args], cwd=self.repo, text=True).strip()

    def test_immutable_ancestor_passes(self):
        self.assertEqual(self.baseline.resolve(self.base, self.repo), self.base)

    def test_missing_moving_same_and_nonancestor_baselines_fail(self):
        self.git('checkout', '-q', '--detach', self.base)
        self.git('commit', '--allow-empty', '-qm', 'other branch')
        other = self.git('rev-parse', 'HEAD')
        self.git('checkout', '-q', '--detach', self.head)
        for revision in ['', 'HEAD^', '--help', 'a' * 40, self.head, other]:
            with self.subTest(revision=revision), self.assertRaises(ValueError):
                self.baseline.resolve(revision, self.repo)


if __name__ == '__main__':
    unittest.main()
