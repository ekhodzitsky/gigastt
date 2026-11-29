#!/usr/bin/env python3
"""Exercise provisioning retries and mirror selection without network or sudo."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ARCHIVE = 'https://archive.ubuntu.com/ubuntu'
AZURE = 'https://azure.archive.ubuntu.com/ubuntu'
RUNNER_MIRROR = 'http://azure.archive.ubuntu.com/ubuntu/ priority:1\n'


def inrelease(mirror, suite):
    return f'{mirror}/dists/{suite}/InRelease'


def reachable(mirror, codename='resolute'):
    return {inrelease(mirror, suite): [0, '200'] for suite in (codename, codename + '-updates')}


class ProvisioningTests(unittest.TestCase):
    def run_installer(self, fail_install=False, fail_update=False, *, mirror=None,
                      codename='resolute', probes=None, fail_tool=None):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root / 'calls'
            probe_log = root / 'probes'
            mirror_file = root / 'mirrors.txt'
            if mirror is not None:
                mirror_file.write_text(mirror)
            mock = root / 'timeout'
            mock.write_text('''#!/bin/sh
echo "$*" >> "$CALLS"
case "$*" in
  *" update") [ "$FAIL_UPDATE" = 0 ] ;;
  *) if [ "$FAIL_INSTALL" = 1 ] && [ ! -f "$CALLS.failed" ]; then
       touch "$CALLS.failed"; exit 1
     fi ;;
esac
''')
            mock.chmod(0o755)
            mock_curl = root / 'curl'
            mock_curl.write_text('''#!/usr/bin/env python3
import json, os, sys
with open(os.environ['PROBES'], 'a') as log:
    log.write(json.dumps(sys.argv[1:]) + '\\n')
code, status = json.loads(os.environ['PROBE_RESPONSES']).get(sys.argv[-1], [28, '000'])
print(status, end='')
sys.exit(code)
''')
            mock_curl.chmod(0o755)
            mock_sudo = root / 'sudo'
            mock_sudo.write_text('''#!/usr/bin/env python3
import os, subprocess, sys
# Only allow editing this temporary fixture, never a real privileged path.
assert sys.argv[1] == 'sed' and sys.argv[-1] == os.environ['MIRROR_FILE']
sys.exit(subprocess.run(sys.argv[1:], check=False).returncode)
''')
            mock_sudo.chmod(0o755)
            for name in ['protoc', 'pkg-config']:
                path = root / name
                path.write_text(f'#!/bin/sh\nexit {int(fail_tool == name)}\n')
                path.chmod(0o755)
            result = subprocess.run(
                ['bash', '-c', 'source "$1"; ci_main "$2" "$3"', 'test',
                 str(Path(__file__).with_name('install-ci-prerequisites.sh')),
                 str(mirror_file), codename],
                env={**os.environ, 'PATH': f'{root}:{os.environ["PATH"]}',
                     'CALLS': str(log), 'FAIL_INSTALL': str(int(fail_install)),
                     'FAIL_UPDATE': str(int(fail_update)), 'PROBES': str(probe_log),
                     'MIRROR_FILE': str(mirror_file), 'PROBE_RESPONSES': json.dumps(probes or {})},
                capture_output=True, text=True, check=False)
            return (result.returncode, log.read_text().splitlines() if log.exists() else [],
                    mirror_file.read_text() if mirror_file.exists() else None,
                    [json.loads(line) for line in probe_log.read_text().splitlines()]
                    if probe_log.exists() else [], result.stderr)

    def test_cached_indexes_do_not_trigger_update(self):
        code, calls, _, _, _ = self.run_installer()
        self.assertEqual(code, 0)
        self.assertEqual(len(calls), 1)
        self.assertIn('--kill-after=10s 120s', calls[0])
        self.assertIn('DPkg::Lock::Timeout=30', calls[0])
        self.assertNotIn(' update', calls[0])

    def test_missing_packages_refresh_indexes_once(self):
        code, calls, _, _, _ = self.run_installer(fail_install=True)
        self.assertEqual(code, 0)
        self.assertEqual(len(calls), 3)
        self.assertTrue(calls[1].endswith(' update'))

    def test_failed_refresh_fails_job(self):
        code, calls, _, _, _ = self.run_installer(fail_install=True, fail_update=True)
        self.assertNotEqual(code, 0)
        self.assertEqual(len(calls), 2)

    def test_archive_available_rewrites_only_known_mirror(self):
        original = (f'# {RUNNER_MIRROR}'
                    'https://unrelated.example/ubuntu/ priority:2\n'
                    'https://archive.ubuntu.com/ubuntu-other/ priority:3\n'
                    'http://azure.archive.ubuntu.com/ubuntu/ priority:1\n')
        # Keep the comment, including its URL, byte-for-byte.
        expected = original.rsplit(RUNNER_MIRROR, 1)[0] + ARCHIVE + '/ priority:1\n'
        code, calls, mirror, probes, _ = self.run_installer(mirror=original, probes=reachable(ARCHIVE))
        self.assertEqual(code, 0)
        self.assertEqual(len(calls), 1)
        self.assertEqual(mirror, expected)
        self.assertEqual([p[-1] for p in probes], [inrelease(ARCHIVE, 'resolute'), inrelease(ARCHIVE, 'resolute-updates')])
        for p in probes:
            self.assertEqual(p[0], '--disable')
            self.assertIn('--head', p)
            self.assertEqual(p[p.index('--proto') + 1], '=https')
            self.assertEqual(p[p.index('--connect-timeout') + 1], '3')
            self.assertEqual(p[p.index('--max-time') + 1], '5')
            self.assertIn('--fail', p)
            self.assertNotIn('--location', p)
            self.assertNotIn('-L', p)

    def test_unavailable_archive_updates_falls_back_to_azure(self):
        responses = {**reachable(ARCHIVE), **reachable(AZURE)}
        responses[inrelease(ARCHIVE, 'resolute-updates')] = [28, '000']
        code, calls, mirror, probes, _ = self.run_installer(mirror=RUNNER_MIRROR, probes=responses)
        self.assertEqual(code, 0)
        self.assertEqual(len(calls), 1)
        self.assertEqual(mirror, AZURE + '/ priority:1\n')
        self.assertEqual([p[-1] for p in probes], [inrelease(ARCHIVE, s) for s in ('resolute', 'resolute-updates')] +
                         [inrelease(AZURE, s) for s in ('resolute', 'resolute-updates')])

    def test_redirect_is_not_a_reachable_https_index(self):
        responses = {inrelease(ARCHIVE, 'resolute'): [0, '301'], **reachable(AZURE)}
        code, _, mirror, probes, _ = self.run_installer(mirror=ARCHIVE + '\n', probes=responses)
        self.assertEqual(code, 0)
        self.assertEqual(mirror, AZURE + '\n')
        self.assertEqual(len(probes), 3)

    def test_both_unverified_try_existing_mirror_and_keep_real_apt_result(self):
        for fail in (False, True):
            with self.subTest(fail=fail):
                code, calls, mirror, probes, stderr = self.run_installer(
                    fail_install=fail, fail_update=fail, mirror=RUNNER_MIRROR)
                self.assertEqual(mirror, RUNNER_MIRROR)
                self.assertEqual([p[-1] for p in probes], [inrelease(ARCHIVE, 'resolute'), inrelease(AZURE, 'resolute')])
                self.assertIn('keeping', stderr.lower())
                self.assertEqual(len(calls), 2 if fail else 1)
                self.assertEqual(code == 0, not fail)

    def test_both_updates_unavailable_keep_existing_https_without_extra_apt_retries(self):
        responses = {inrelease(m, 'resolute'): [0, '200'] for m in (ARCHIVE, AZURE)}
        code, calls, actual, probes, stderr = self.run_installer(
            mirror=AZURE + '/ priority:1\n', probes=responses, fail_install=True)
        self.assertEqual(code, 0)
        self.assertEqual(actual, AZURE + '/ priority:1\n')
        self.assertEqual(len(probes), 4)
        self.assertIn('keeping', stderr.lower())
        self.assertEqual(len(calls), 3)
        self.assertTrue(calls[1].endswith(' update'))

    def test_fallback_selected_before_stale_index_recovery(self):
        responses = {inrelease(ARCHIVE, 'resolute'): [0, '503'], **reachable(AZURE)}
        code, calls, actual, probes, _ = self.run_installer(
            mirror=RUNNER_MIRROR, probes=responses, fail_install=True)
        self.assertEqual(code, 0)
        self.assertEqual(actual, AZURE + '/ priority:1\n')
        self.assertEqual(len(probes), 3)
        self.assertEqual(len(calls), 3)
        self.assertTrue(calls[1].endswith(' update'))
        self.assertEqual(calls[0], calls[2])

    def test_unrelated_mirror_or_unknown_codename_is_unchanged(self):
        unrelated = '# http://azure.archive.ubuntu.com/ubuntu\nhttps://other.example/ubuntu\n'
        for mirror, codename in ((unrelated, 'resolute'), (RUNNER_MIRROR, ''), (RUNNER_MIRROR, '../bad')):
            with self.subTest(mirror=mirror, codename=codename):
                code, calls, actual, probes, _ = self.run_installer(mirror=mirror, codename=codename)
                self.assertEqual(code, 0)
                self.assertEqual(len(calls), 1)
                self.assertEqual(actual, mirror)
                self.assertEqual(probes, [])

    def test_required_tools_are_not_skipped(self):
        for tool in ('protoc', 'pkg-config'):
            with self.subTest(tool=tool):
                code, calls, _, _, _ = self.run_installer(fail_tool=tool)
                self.assertNotEqual(code, 0)
                self.assertEqual(len(calls), 1)


if __name__ == '__main__':
    unittest.main()
