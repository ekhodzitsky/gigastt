import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

from build_cache_inventory import Limits, inventory, read_manifest, read_worktrees

MARKER = b'Signature: 8a477f597d28d172789f06886806bc55\n'
REVISION = 'a' * 40


class InventoryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.owner = self.root / 'worktree'
        self.owner.mkdir()
        self.other_owner = self.root / 'other-worktree'
        self.other_owner.mkdir()
        self.external = self.root / 'external'
        self.external.mkdir()
        self.target = self.external / 'target'
        self.target.mkdir()
        (self.target / 'CACHEDIR.TAG').write_bytes(MARKER)
        (self.target / 'object.o').write_bytes(b'build-only')
        self.receipt = self.root / 'proof.json'
        self.receipt.write_text('synthetic evidence')
        self.ref = {'path': str(self.receipt), 'sha256': hashlib.sha256(self.receipt.read_bytes()).hexdigest()}
        self.proc = self.root / 'proc'
        self.proc.mkdir()
        (self.proc / 'locks').write_text('')
        (self.proc / 'self').mkdir()
        self.mountinfo = self.proc / 'self' / 'mountinfo'
        self.mountinfo.write_text('1 0 0:1 / / rw - tmpfs tmpfs rw\n')
        self.worktrees = {self.owner: REVISION, self.other_owner: REVISION}
        self.row = {
            'directory': str(self.target),
            'owners': [{'worktree': str(self.owner), 'revision': REVISION}],
            'phase': 'completed',
            'consumer_state': 'none_known',
            'ownership_receipt': dict(self.ref),
            'proof_receipts': [dict(self.ref)],
            'restore_receipt': dict(self.ref),
            'retained_paths': [],
        }
        self.manifest = {'schema': 1, 'external_roots': [str(self.external)], 'targets': [self.row]}

    def report(self, local=False, limits=None):
        return inventory(self.manifest, self.worktrees, self.proc, limits or Limits(), local=local)

    def row_report(self, **kwargs):
        return self.report(**kwargs)['targets'][0]

    def test_completed_owned_candidate_only_for_manual_review(self):
        result = self.row_report()
        self.assertEqual(result['classification'], 'candidate_for_manual_review')
        self.assertEqual(result['reasons'], [])
        self.assertGreaterEqual(result['allocated_unique_bytes'], (self.target / 'object.o').stat().st_blocks * 512)
        self.assertGreater(result['filesystem_available_bytes'], 0)
        self.assertNotIn(str(self.root), json.dumps(self.report()))
        local = self.row_report(local=True)
        self.assertEqual(local['directory'], str(self.target))
        self.assertEqual(local['proof_receipts'], [self.ref])
        self.assertEqual((self.target / 'object.o').read_bytes(), b'build-only')

    def test_phase_active_unknown_and_stale_revision(self):
        for phase, reason in [('active', 'owner_active'), ('unknown', 'owner_phase_unknown')]:
            self.row['phase'] = phase
            self.assertIn(reason, self.row_report()['reasons'])
        self.row['phase'] = 'completed'
        self.row['owners'][0]['revision'] = 'b' * 40
        self.assertIn('owner_revision_mismatch', self.row_report()['reasons'])
        self.row['owners'] = []
        self.assertIn('ownership_unknown', self.row_report()['reasons'])

    def test_shared_and_unrelated(self):
        self.row['owners'].append({'worktree': str(self.other_owner), 'revision': REVISION})
        self.assertIn('shared_target', self.row_report()['reasons'])
        self.row['owners'] = [{'worktree': str(self.root / 'unrelated'), 'revision': REVISION}]
        self.assertIn('unregistered_owner', self.row_report()['reasons'])

    def test_missing_symlink_and_inside_source(self):
        missing = self.external / 'missing'
        self.row['directory'] = str(missing)
        self.assertIn('target_missing', self.row_report()['reasons'])
        alias = self.external / 'alias'
        alias.symlink_to(self.target)
        self.row['directory'] = str(alias)
        self.assertIn('target_path_not_canonical', self.row_report()['reasons'])
        self.row['directory'] = str(self.owner)
        self.assertIn('target_outside_declared_scope', self.row_report()['reasons'])
        self.assertEqual((self.target / 'object.o').read_bytes(), b'build-only')

    def test_internal_symlink_hardlink_and_scan_limit(self):
        (self.target / 'link').symlink_to(self.receipt)
        result = self.row_report()
        self.assertIn('target_contains_symlink', result['reasons'])
        self.assertEqual(self.receipt.read_text(), 'synthetic evidence')
        (self.target / 'link').unlink()
        os.link(self.target / 'object.o', self.root / 'elsewhere')
        self.assertIn('external_hardlink_uncertainty', self.row_report()['reasons'])
        self.assertIn('target_scan_incomplete', self.row_report(limits=Limits(max_entries=1))['reasons'])

    def test_proof_retention_and_bad_hash(self):
        self.row['retained_paths'] = [str(self.target / 'object.o')]
        self.assertIn('retained_path_overlap', self.row_report()['reasons'])
        self.row['retained_paths'] = []
        self.row['restore_receipt']['sha256'] = '0' * 64
        self.assertIn('restore_receipt_unverified', self.row_report()['reasons'])
        self.row['restore_receipt'] = dict(self.ref)
        inside = self.target / 'object.o'
        self.row['proof_receipts'] = [{'path': str(inside), 'sha256': hashlib.sha256(inside.read_bytes()).hexdigest()}]
        self.assertIn('retained_path_overlap', self.row_report()['reasons'])

    def test_process_fd_and_lock_activity_without_command_line(self):
        process = self.proc / '123'
        process.mkdir()
        (process / 'cwd').symlink_to(self.root)
        (process / 'exe').symlink_to(self.receipt)
        # A fabricated cmdline containing sensitive text must never be consumed or reported.
        (process / 'cmdline').write_text('PRIVATE_ARG')
        (process / 'fd').mkdir()
        (process / 'fd' / '3').symlink_to(self.target / 'object.o')
        result = self.row_report()
        self.assertIn('live_process_consumer', result['reasons'])
        self.assertNotIn('PRIVATE_ARG', json.dumps(self.report(local=True)))
        (process / 'fd' / '3').unlink()
        st = (self.target / 'object.o').stat()
        (self.proc / 'locks').write_text(f'1: FLOCK ADVISORY WRITE 123 {os.major(st.st_dev):x}:{os.minor(st.st_dev):x}:{st.st_ino} 0 EOF\n')
        self.assertIn('live_inode_lock', self.row_report()['reasons'])

    def test_missing_process_or_lock_evidence_is_ineligible(self):
        (self.proc / 'locks').unlink()
        self.assertIn('lock_scan_uncertain', self.row_report()['reasons'])
        (self.proc / 'locks').write_text('')
        process = self.proc / '123'
        process.mkdir()
        self.assertIn('process_scan_uncertain', self.row_report()['reasons'])

    def test_duplicate_directory_and_cross_target_proof(self):
        import copy
        other = copy.deepcopy(self.row)
        self.manifest['targets'].append(other)
        reports = self.report()['targets']
        self.assertTrue(all('shared_target' in r['reasons'] for r in reports))
        self.manifest['targets'].pop()
        second = self.external / 'second'
        second.mkdir()
        (second / 'CACHEDIR.TAG').write_bytes(MARKER)
        reference = second / 'retained'
        reference.write_bytes(b'proof')
        other['directory'] = str(second)
        other['owners'] = [{'worktree': str(self.other_owner), 'revision': REVISION}]
        self.manifest['targets'].append(other)
        self.row['proof_receipts'].append({'path': str(reference), 'sha256': hashlib.sha256(reference.read_bytes()).hexdigest()})
        self.assertIn('retained_path_overlap', self.report()['targets'][1]['reasons'])

    def test_alias_and_cross_target_retention_cannot_hide_shared_use(self):
        import copy
        alias = self.external / 'alias'
        alias.symlink_to(self.target)
        other = copy.deepcopy(self.row)
        other['directory'] = str(alias)
        other['owners'] = [{'worktree': str(self.other_owner), 'revision': REVISION}]
        self.manifest['targets'].append(other)
        self.assertTrue(all('shared_target' in r['reasons'] for r in self.report()['targets']))
        self.manifest['targets'].pop()
        self.row['retained_paths'] = [str(alias / 'object.o')]
        self.assertIn('retained_path_overlap', self.row_report()['reasons'])

    def test_internal_hardlinks_count_allocated_blocks_once(self):
        os.link(self.target / 'object.o', self.target / 'same.o')
        result = self.row_report()
        stats = [self.target.stat(), *(p.lstat() for p in self.target.iterdir())]
        expected = sum({(st.st_dev, st.st_ino): st.st_blocks * 512 for st in stats}.values())
        self.assertEqual(result['allocated_unique_bytes'], expected)
        self.assertNotIn('external_hardlink_uncertainty', result['reasons'])
        self.assertEqual(result['classification'], 'candidate_for_manual_review')

    def test_default_target_allowed_but_arbitrary_source_children_not_scanned(self):
        self.manifest['external_roots'] = []
        default = self.owner / 'target'
        default.mkdir()
        (default / 'CACHEDIR.TAG').write_bytes(MARKER)
        self.row['directory'] = str(default)
        self.assertEqual(self.row_report()['classification'], 'candidate_for_manual_review')
        source = self.owner / 'src'
        source.mkdir()
        (source / 'CACHEDIR.TAG').write_bytes(MARKER)
        self.manifest['external_roots'] = [str(self.owner)]
        self.row['directory'] = str(source)
        report = self.row_report()
        self.assertIn('target_outside_declared_scope', report['reasons'])
        self.assertIsNone(report['allocated_unique_bytes'])

    def test_process_budget_and_unknown_marker(self):
        process = self.proc / '123'
        process.mkdir()
        (process / 'cwd').symlink_to(self.owner)
        (process / 'exe').symlink_to(self.receipt)
        (process / 'fd').mkdir()
        for i in range(2):
            (process / 'fd' / str(i)).symlink_to(self.receipt)
        report = self.row_report(limits=Limits(max_fds_per_process=1))
        self.assertIn('live_process_consumer', report['reasons'])
        self.assertIn('process_scan_uncertain', report['reasons'])
        (self.target / 'CACHEDIR.TAG').write_bytes(b'not a cache marker')
        self.assertIn('cargo_cache_marker_missing_or_invalid', self.row_report()['reasons'])

    def test_source_tree_or_repository_marker_disqualifies_target(self):
        default = self.owner / 'target'
        default.mkdir()
        (default / 'CACHEDIR.TAG').write_bytes(MARKER)
        nested = default / 'linked'
        nested.mkdir()
        self.worktrees[nested] = REVISION
        self.row['directory'] = str(default)
        self.assertIn('target_outside_declared_scope', self.row_report()['reasons'])
        self.row['directory'] = str(self.target)
        (self.target / '.git').mkdir()
        (self.target / '.git' / 'private').write_bytes(b'never scan')
        result = self.row_report()
        self.assertIn('target_contains_repository_marker', result['reasons'])
        self.assertFalse(result['target_scan_complete'])

    def test_actual_git_worktree_registry_and_locked_registration(self):
        import subprocess
        repo = self.root / 'repo'
        repo.mkdir()
        def git(*args):
            return subprocess.check_output(['git', '-C', str(repo), *args], stderr=subprocess.DEVNULL)
        git('init', '-q')
        git('config', 'user.email', 'test@example.invalid')
        git('config', 'user.name', 'Test')
        git('config', 'core.hooksPath', '/dev/null')
        project = repo / 'crates/gigastt-core'
        project.mkdir(parents=True)
        (project / 'Cargo.toml').write_text('[package]\nname = "gigastt-core"\n')
        git('add', '.')
        git('commit', '-qm', 'fixture')
        revision = git('rev-parse', 'HEAD').decode().strip()
        linked = self.root / 'linked tree'
        git('worktree', 'add', '--detach', str(linked), revision)
        self.assertEqual(read_worktrees(repo), {repo: revision, linked: revision})
        from unittest.mock import patch
        with patch.dict(os.environ, {'GIT_DIR': str(self.root / 'not-the-repo')}):
            self.assertEqual(read_worktrees(repo), {repo: revision, linked: revision})
        git('worktree', 'lock', str(linked))
        self.assertEqual(read_worktrees(repo), {repo: revision, linked: None})

    def test_same_device_mount_boundary_never_descends(self):
        mounted = self.target / 'mounted directory'
        mounted.mkdir()
        (mounted / 'unrelated').write_bytes(b'unrelated')
        self.assertEqual(mounted.stat().st_dev, self.target.stat().st_dev)
        original = self.mountinfo.read_text()
        escaped = str(mounted).replace(' ', r'\040')
        self.mountinfo.write_text(original + f'2 1 0:1 /source {escaped} rw - tmpfs tmpfs rw\n')
        result = self.row_report()
        self.assertIn('target_contains_mount_boundary', result['reasons'])
        self.assertFalse(result['target_scan_complete'])
        # Only the marker, object and the boundary entry may be observed,
        # never the unrelated child file.
        self.assertEqual(result['entries_observed'], 3)
        escaped_root = str(self.target).replace(' ', r'\040')
        self.mountinfo.write_text(original + f'3 1 0:1 /source {escaped_root} rw - tmpfs tmpfs rw\n')
        root = self.row_report()
        self.assertIn('target_mount_boundary', root['reasons'])
        self.assertEqual(root['entries_observed'], 0)
        marker = str(self.target / 'CACHEDIR.TAG').replace(' ', r'\040')
        self.mountinfo.write_text(original + f'4 1 0:1 /source {marker} rw - tmpfs tmpfs rw\n')
        marker_report = self.row_report()
        self.assertIn('target_contains_mount_boundary', marker_report['reasons'])
        self.assertEqual(marker_report['entries_observed'], 0)

    def test_unavailable_mountinfo_disallows_traversal(self):
        self.mountinfo.unlink()
        report = self.row_report()
        self.assertIn('mount_scan_uncertain', report['reasons'])
        self.assertEqual(report['entries_observed'], 0)

    def test_missing_declared_retained_artifact_outside_target(self):
        self.row['retained_paths'] = [str(self.root / 'missing-artifact')]
        self.assertIn('retained_path_unverified', self.row_report()['reasons'])
        self.row['retained_paths'] = [str(self.receipt)]
        self.assertEqual(self.row_report()['classification'], 'candidate_for_manual_review')

    def test_manifest_validation(self):
        path = self.root / 'inventory.json'
        path.write_text(json.dumps(self.manifest))
        self.assertEqual(read_manifest(path), self.manifest)
        path.write_text('{"schema":1,"schema":1,"external_roots":[],"targets":[]}')
        with self.assertRaises(ValueError):
            read_manifest(path)


if __name__ == '__main__':
    unittest.main()
