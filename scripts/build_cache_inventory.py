#!/usr/bin/env python3
"""Read-only, explicitly scoped inventory of local Cargo build directories."""
import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tomllib

MAX_MANIFEST = 256 * 1024
MAX_RECEIPT = 16 * 1024 * 1024
MAX_ALL_RECEIPTS = 64 * 1024 * 1024
MAX_TARGETS = 16
LOCK_BYTES = 1024 * 1024
MOUNT_BYTES = 1024 * 1024
CACHE_MARKER = b'Signature: 8a477f597d28d172789f06886806bc55'
HEX = re.compile(r'[0-9a-f]{64}\Z')
REVISION = re.compile(r'(?:[0-9a-f]{40}|[0-9a-f]{64})\Z')
LOCK_INODE = re.compile(r'([0-9a-fA-F]+):([0-9a-fA-F]+):([0-9]+)\Z')
ROW_FIELDS = {'directory', 'owners', 'phase', 'consumer_state', 'ownership_receipt',
              'proof_receipts', 'restore_receipt', 'retained_paths'}


@dataclass(frozen=True)
class Limits:
    max_entries: int = 50_000  # shared over all explicitly selected targets
    max_depth: int = 32
    max_processes: int = 1024
    max_fds_per_process: int = 256


def require(ok, message):
    if not ok:
        raise ValueError(message)


def absolute(value):
    require(isinstance(value, str) and not any(ord(c) < 32 for c in value),
            'invalid absolute path')
    path = Path(value)
    require(path.is_absolute() and str(path) == value and '..' not in path.parts,
            'path must be absolute and lexically normalized')
    return path


def canonical(path):
    try:
        return path.resolve(strict=True) == path
    except (OSError, RuntimeError):
        return False


def checked_reference(ref):
    if ref is None:
        return
    require(isinstance(ref, dict) and set(ref) == {'path', 'sha256'},
            'invalid receipt reference')
    absolute(ref['path'])
    require(isinstance(ref['sha256'], str) and HEX.fullmatch(ref['sha256']),
            'invalid receipt SHA256')


def bounded_list(value, maximum, label):
    require(isinstance(value, list) and len(value) <= maximum, f'invalid {label}')
    return value


def validate_manifest(value):
    require(isinstance(value, dict) and set(value) == {'schema', 'external_roots', 'targets'}
            and type(value['schema']) is int and value['schema'] == 1, 'invalid manifest schema')
    for path in bounded_list(value['external_roots'], MAX_TARGETS, 'external roots'):
        absolute(path)
    for row in bounded_list(value['targets'], MAX_TARGETS, 'targets'):
        require(isinstance(row, dict) and set(row) == ROW_FIELDS, 'invalid target record')
        absolute(row['directory'])
        require(row['phase'] in ('completed', 'active', 'unknown'), 'invalid owner phase')
        require(row['consumer_state'] in ('none_known', 'active', 'unknown'),
                'invalid declared consumer state')
        for owner in bounded_list(row['owners'], 8, 'owners'):
            require(isinstance(owner, dict) and set(owner) == {'worktree', 'revision'},
                    'invalid worktree owner')
            absolute(owner['worktree'])
            require(isinstance(owner['revision'], str) and REVISION.fullmatch(owner['revision']),
                    'invalid owner revision')
        checked_reference(row['ownership_receipt'])
        checked_reference(row['restore_receipt'])
        for ref in bounded_list(row['proof_receipts'], 32, 'proof receipts'):
            require(ref is not None, 'missing proof receipt')
            checked_reference(ref)
        for path in bounded_list(row['retained_paths'], 64, 'retained paths'):
            absolute(path)


def regular_bytes(path, limit):
    """Open a regular local file with no final symlink/FIFO traversal."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    with os.fdopen(fd, 'rb') as f:
        st = os.fstat(f.fileno())
        require(stat.S_ISREG(st.st_mode), 'file is not regular')
        data = f.read(limit + 1)
        require(len(data) <= limit, 'file exceeds read limit')
        return data


def read_manifest(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, 'duplicate manifest key')
            result[key] = value
        return result

    value = json.loads(regular_bytes(path, MAX_MANIFEST), object_pairs_hook=unique)
    validate_manifest(value)
    return value


def verify_references(refs):
    """Verify bounded exact receipt bytes once per declared path/hash."""
    result = {}
    remaining = MAX_ALL_RECEIPTS
    for ref in refs:
        key = (ref['path'], ref['sha256'])
        if key in result:
            continue
        result[key] = False
        path = absolute(ref['path'])
        try:
            if not canonical(path):
                continue
            st = path.lstat()
            if not stat.S_ISREG(st.st_mode) or st.st_size > min(MAX_RECEIPT, remaining - 1):
                continue
            remaining -= st.st_size + 1
            result[key] = hashlib.sha256(regular_bytes(path, st.st_size)).hexdigest() == ref['sha256']
        except (OSError, ValueError):
            continue
    return result


def git_read(repo, *args):
    env = {key: value for key, value in os.environ.items() if not key.startswith('GIT_')}
    env['GIT_OPTIONAL_LOCKS'] = '0'
    result = subprocess.run(['git', '-C', str(repo), *args], check=True, timeout=10, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    require(len(result.stdout) <= 1024 * 1024, 'git inventory exceeds limit')
    return result.stdout


def read_worktrees(repo):
    # Confirm the explicitly selected Git project is gigastt before interpreting
    # registrations. Do not infer ownership from directory names or remote URLs.
    manifest = tomllib.loads(git_read(repo, 'show', 'HEAD:crates/gigastt-core/Cargo.toml').decode())
    require(manifest.get('package', {}).get('name') == 'gigastt-core', 'repository is not gigastt')
    records = git_read(repo, 'worktree', 'list', '--porcelain', '-z').split(b'\0\0')
    require(len(records) <= 1025, 'too many registered worktrees')
    result = {}
    for raw in records:
        fields = {}
        for field in os.fsdecode(raw).strip('\0').split('\0'):
            if field:
                key, _, value = field.partition(' ')
                require(key not in fields, 'duplicate worktree field')
                fields[key] = value
        if not fields:
            continue
        path = absolute(fields['worktree'])
        revision = fields.get('HEAD', '')
        require(path not in result, 'duplicate registered worktree')
        trusted = (not any(k in fields for k in ('locked', 'prunable', 'bare'))
                   and canonical(path) and REVISION.fullmatch(revision))
        # Even an unusable registration protects its source directory.
        result[path] = revision if trusted else None
    return result


def overlap(a, b):
    return a.is_relative_to(b) or b.is_relative_to(a)


def references(row):
    return [r for r in (row['ownership_receipt'], row['restore_receipt'],
                        *row['proof_receipts']) if r is not None]


def scan_target(path, remaining, limits, mountpoints):
    """Count unique allocated inode blocks; never follow a child symlink."""
    reasons = set()
    inodes = {}
    seen = 0
    symlinks = 0
    root_identity = path.lstat()
    root_device = root_identity.st_dev
    complete = True

    def account(st):
        key = (st.st_dev, st.st_ino)
        # File link count compared with observed links detects possible
        # external aliases. Directory st_nlink is not a file alias count.
        record = inodes.setdefault(key, [st.st_blocks * 512, 0,
                                         st.st_nlink if stat.S_ISREG(st.st_mode) else 1])
        record[1] += 1

    def visit(fd, depth, directory):
        nonlocal seen, complete, symlinks
        if depth > limits.max_depth:
            complete = False
            return
        with os.scandir(fd) as entries:
            for entry in entries:
                if seen >= remaining:
                    complete = False
                    return
                seen += 1
                child_path = directory / entry.name
                if child_path in mountpoints:
                    reasons.add('target_contains_mount_boundary')
                    complete = False
                    continue
                try:
                    st = entry.stat(follow_symlinks=False)
                    if st.st_dev != root_device:
                        reasons.add('target_contains_other_filesystem')
                        complete = False
                        continue
                    account(st)
                    if entry.name == '.git':
                        reasons.add('target_contains_repository_marker')
                        complete = False
                        continue
                    if stat.S_ISLNK(st.st_mode):
                        symlinks += 1
                        reasons.add('target_contains_symlink')
                    elif stat.S_ISDIR(st.st_mode):
                        child = os.open(entry.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
                                        | os.O_CLOEXEC, dir_fd=fd)
                        try:
                            current = os.fstat(child)
                            if (current.st_dev, current.st_ino) != (st.st_dev, st.st_ino):
                                complete = False
                            else:
                                visit(child, depth + 1, child_path)
                        finally:
                            os.close(child)
                    elif not stat.S_ISREG(st.st_mode):
                        reasons.add('target_contains_special_file')
                except OSError:
                    complete = False

    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            st = os.fstat(fd)
            if (st.st_dev, st.st_ino) != (root_device, root_identity.st_ino):
                complete = False
            else:
                account(st)
                if remaining:
                    visit(fd, 0, path)
                else:
                    complete = False
            free = os.fstatvfs(fd)
            available = free.f_bavail * free.f_frsize
        finally:
            os.close(fd)
    except OSError:
        complete = False
        available = None
    if not complete:
        reasons.add('target_scan_incomplete')
    if any(nlink > observed for _, observed, nlink in inodes.values()):
        reasons.add('external_hardlink_uncertainty')
    return {
        'entries_observed': seen, 'unique_inodes_observed': len(inodes),
        'allocated_unique_bytes': sum(blocks for blocks, _, _ in inodes.values()),
        'filesystem_available_bytes': available, 'target_scan_complete': complete,
        'symlinks_observed': symlinks,
    }, set(inodes), reasons


def scan_processes(proc, scopes, limits):
    """Observe same-user cwd/executable/open file paths, never arguments/env."""
    consumers = set()
    uncertain = False
    scanned = 0
    numeric = 0

    def observe(path):
        raw = os.readlink(path)
        if raw.endswith(' (deleted)'):
            raw = raw.removesuffix(' (deleted)')
        if raw.startswith('/'):
            loc = Path(raw)
            for index, paths in enumerate(scopes):
                if any(loc.is_relative_to(p) for p in paths):
                    consumers.add(index)

    try:
        with os.scandir(proc) as entries:
            for entry in entries:
                if not entry.name.isdecimal():
                    continue
                numeric += 1
                if numeric > limits.max_processes:
                    uncertain = True
                    break
                path = Path(entry.path)
                if entry.name == str(os.getpid()):
                    continue
                try:
                    if entry.stat(follow_symlinks=False).st_uid != os.geteuid():
                        continue
                    scanned += 1
                    for link in ('cwd', 'exe'):
                        observe(path / link)
                    with os.scandir(path / 'fd') as fds:
                        for count, fd in enumerate(fds, 1):
                            if count > limits.max_fds_per_process:
                                uncertain = True
                                break
                            try:
                                observe(Path(fd.path))
                            except FileNotFoundError:
                                # A descriptor closed before its snapshot.
                                uncertain = True
                except (OSError, ValueError):
                    # Processes may exit or be inaccessible during the scan.
                    uncertain = True
    except OSError:
        uncertain = True
    return consumers, uncertain, scanned


def scan_locks(proc, inode_sets):
    active = set()
    try:
        # /proc/locks is a pseudo-file with st_size zero; use bounded reads.
        lines = regular_bytes(proc / 'locks', LOCK_BYTES).decode('ascii').splitlines()
        for line in lines:
            match = next((m for token in line.split() if (m := LOCK_INODE.fullmatch(token))), None)
            if match is None:
                return active, True
            major, minor, inode = match.groups()
            key = (os.makedev(int(major, 16), int(minor, 16)), int(inode))
            for i, inodes in enumerate(inode_sets):
                if key in inodes:
                    active.add(i)
        return active, False
    except (OSError, ValueError, OverflowError):
        return active, True


def scan_mountpoints(proc):
    """Bounded Linux mount namespace snapshot, including same-device binds."""
    escapes = {b'040': b' ', b'011': b'\t', b'012': b'\n', b'134': b'\\'}
    points = set()
    try:
        for line in regular_bytes(proc / 'self' / 'mountinfo', MOUNT_BYTES).splitlines():
            fields = line.split()
            require(len(fields) >= 10 and b'-' in fields[6:] and fields[0].isdigit()
                    and fields[1].isdigit(), 'invalid mountinfo record')
            raw = fields[4]
            # Linux mountinfo escapes these four characters in its path fields.
            # Reject unrecognized escapes rather than misidentify a boundary.
            require(not re.search(rb'\\(?!040|011|012|134)', raw), 'invalid mountinfo escape')
            decoded = re.sub(rb'\\(040|011|012|134)', lambda m: escapes[m[1]], raw)
            point = Path(os.fsdecode(decoded))
            require(point.is_absolute() and '..' not in point.parts, 'invalid mountpoint')
            points.add(point)
        require(points, 'empty mountinfo')
        return points, False
    except (OSError, ValueError):
        return set(), True


def retained_path_verified(path):
    try:
        if not canonical(path):
            return False
        st = path.lstat()
        if stat.S_ISREG(st.st_mode):
            mode = os.R_OK
        elif stat.S_ISDIR(st.st_mode):
            mode = os.R_OK | os.X_OK
        else:
            return False
        return os.access(path, mode, effective_ids=True)
    except OSError:
        return False


def inventory(manifest, worktrees, proc, limits, *, local=False):
    validate_manifest(manifest)
    roots = [absolute(x) for x in manifest['external_roots']]
    roots = [p for p in roots if canonical(p) and p.is_dir()]
    rows = manifest['targets']
    mountpoints, mount_uncertain = scan_mountpoints(proc) if rows else (set(), False)
    targets = [absolute(row['directory']) for row in rows]
    # Retention is global: another record's evidence can refer into this target.
    retained = [absolute(x) for row in rows for x in row['retained_paths']]
    refs = [ref for row in rows for ref in references(row)]
    retained += [absolute(ref['path']) for ref in refs]
    verified_refs = verify_references(refs)

    def verified(ref):
        return ref is not None and verified_refs[(ref['path'], ref['sha256'])]
    alias_uncertain = False

    def resolve_for_overlap(path):
        nonlocal alias_uncertain
        try:
            return path.resolve(strict=False)
        except (OSError, RuntimeError):
            alias_uncertain = True
            return path

    resolved_targets = [resolve_for_overlap(path) for path in targets]
    # An explicit path through a symlink is itself unqualified, and must
    # also protect an otherwise canonical target referenced by that alias.
    retained += [resolve_for_overlap(path) for path in retained]
    source_scopes = set(worktrees) | {resolve_for_overlap(path) for path in worktrees}
    scopes = []
    inode_sets = []
    root_identities = []
    reports = []
    all_reasons = []
    remaining = limits.max_entries
    for i, (row, path) in enumerate(zip(rows, targets, strict=True)):
        reasons = set()
        all_reasons.append(reasons)
        owners = [absolute(x['worktree']) for x in row['owners']]
        scopes.append([path, *owners])
        if not owners:
            reasons.add('ownership_unknown')
        resolved = resolved_targets[i]
        if len(owners) > 1 or resolved_targets.count(resolved) > 1:
            reasons.add('shared_target')
        if any(other != resolved and overlap(other, resolved) for other in resolved_targets):
            reasons.add('overlapping_targets')
        if alias_uncertain:
            reasons.add('path_alias_uncertainty')
        for owner, declared in zip(owners, row['owners'], strict=True):
            if owner not in worktrees:
                reasons.add('unregistered_owner')
            elif worktrees[owner] is None:
                reasons.add('owner_registration_unusable')
            elif worktrees[owner] != declared['revision']:
                reasons.add('owner_revision_mismatch')
        if row['phase'] != 'completed':
            reasons.add('owner_active' if row['phase'] == 'active' else 'owner_phase_unknown')
        if row['consumer_state'] != 'none_known':
            reasons.add('declared_consumer_active' if row['consumer_state'] == 'active'
                        else 'declared_consumer_unknown')
        if any(overlap(resolved, p) or overlap(path, p) for p in retained):
            reasons.add('retained_path_overlap')
        if not all(retained_path_verified(absolute(p)) for p in row['retained_paths']):
            reasons.add('retained_path_unverified')
        if mount_uncertain:
            reasons.add('mount_scan_uncertain')
        elif resolved in mountpoints:
            reasons.add('target_mount_boundary')
        owner_proof = verified(row['ownership_receipt'])
        proofs = [verified(ref) for ref in row['proof_receipts']]
        restore = verified(row['restore_receipt'])
        if not owner_proof:
            reasons.add('ownership_receipt_unverified')
        if not proofs or not all(proofs):
            reasons.add('proof_receipts_unverified')
        if not restore:
            reasons.add('restore_receipt_unverified')
        owner_default = (any(path == owner / 'target' and worktrees.get(owner) is not None
                             for owner in owners)
                         and not any(owner.is_relative_to(resolved) for owner in source_scopes))
        external = (path.parent in roots and any(worktrees.get(owner) is not None for owner in owners)
                    and not any(overlap(resolved, owner) for owner in source_scopes))
        allowed = owner_default or external
        if not allowed:
            reasons.add('target_outside_declared_scope')
        stats = {
            'entries_observed': 0, 'unique_inodes_observed': 0, 'allocated_unique_bytes': None,
            'filesystem_available_bytes': None, 'target_scan_complete': False, 'symlinks_observed': 0,
        }
        inodes = set()
        identity = None
        try:
            st = path.lstat()
            if stat.S_ISDIR(st.st_mode):
                identity = {'device': st.st_dev, 'inode': st.st_ino}
            if not stat.S_ISDIR(st.st_mode) or not canonical(path):
                reasons.add('target_path_not_canonical')
            elif allowed and not mount_uncertain and path / 'CACHEDIR.TAG' in mountpoints:
                reasons.add('target_contains_mount_boundary')
            elif allowed and not mount_uncertain and resolved not in mountpoints:
                try:
                    # Standard Cargo cache directory signature; bounded prefix read.
                    marker = regular_bytes(path / 'CACHEDIR.TAG', 4096)
                    require(marker.splitlines()[0] == CACHE_MARKER, 'not a Cargo cache marker')
                except (OSError, ValueError, IndexError):
                    reasons.add('cargo_cache_marker_missing_or_invalid')
                else:
                    stats, inodes, observed_reasons = scan_target(path, remaining, limits, mountpoints)
                    remaining -= stats['entries_observed']
                    reasons.update(observed_reasons)
                    after = path.lstat()
                    if (after.st_dev, after.st_ino) != (st.st_dev, st.st_ino):
                        reasons.add('target_identity_uncertain')
        except FileNotFoundError:
            reasons.add('target_missing')
        except OSError:
            reasons.add('target_scan_incomplete')
        inode_sets.append(inodes)
        root_identities.append(None if identity is None else (identity['device'], identity['inode']))
        report = {'target': f'target_{i + 1:03}', 'owner_count': len(owners),
                  'owner_phase': row['phase'], 'declared_consumer_state': row['consumer_state'],
                  'ownership_receipt_verified': owner_proof, 'proof_receipts_count': len(proofs),
                  'proof_receipts_verified': sum(proofs), 'restore_receipt_verified': restore,
                  **stats}
        if local:
            report.update(directory=row['directory'], owners=row['owners'],
                          ownership_receipt=row['ownership_receipt'],
                          proof_receipts=row['proof_receipts'], restore_receipt=row['restore_receipt'],
                          retained_paths=row['retained_paths'], observed_root_identity=identity)
        reports.append(report)
    # A directory can have another non-symlink alias (for example a bind
    # mount). Repeated observed root inode identities disqualify both.
    for i, identity in enumerate(root_identities):
        if identity is not None and root_identities.count(identity) > 1:
            all_reasons[i].add('shared_target')
    consumers, process_uncertain, scanned = scan_processes(proc, scopes, limits) if rows else (set(), False, 0)
    locks, lock_uncertain = scan_locks(proc, inode_sets) if rows else (set(), False)
    for i, (report, reasons) in enumerate(zip(reports, all_reasons, strict=True)):
        if i in consumers:
            reasons.add('live_process_consumer')
        if i in locks:
            reasons.add('live_inode_lock')
        if process_uncertain:
            reasons.add('process_scan_uncertain')
        if lock_uncertain:
            reasons.add('lock_scan_uncertain')
        report['reasons'] = sorted(reasons)
        report['classification'] = 'ineligible' if reasons else 'candidate_for_manual_review'
    return {'schema': 1, 'scope': 'private_local_details' if local else 'sanitized_aggregate',
            'read_only': True, 'candidate_is_not_deletion_authorization': True,
            'process_observation_scope': 'same_user_proc_directory_ownership_only_no_future_idle_guarantee',
            'activity_snapshot_performed': bool(rows),
            'same_user_processes_attempted': scanned, 'process_scan_uncertain': process_uncertain,
            'lock_scan_uncertain': lock_uncertain, 'mount_scan_uncertain': mount_uncertain,
            'targets': reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--local-details', action='store_true',
                        help='print private paths and receipt identities to local stdout only')
    parser.add_argument('--max-entries', type=int, default=Limits.max_entries)
    parser.add_argument('--max-processes', type=int, default=Limits.max_processes)
    parser.add_argument('--max-fds-per-process', type=int, default=Limits.max_fds_per_process)
    args = parser.parse_args()
    try:
        require(sys.platform.startswith('linux'), 'Linux proc inventory required')
        require(1 <= args.max_entries <= 1_000_000 and 1 <= args.max_processes <= 16_384
                and 1 <= args.max_fds_per_process <= 4096, 'invalid scan budget')
        limits = Limits(max_entries=args.max_entries, max_processes=args.max_processes,
                        max_fds_per_process=args.max_fds_per_process)
        result = inventory(read_manifest(args.manifest), read_worktrees(args.repo),
                           Path('/proc'), limits, local=args.local_details)
        print(json.dumps(result, sort_keys=True, indent=2))
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        # Exception strings can contain private filenames; never print them.
        print('Inventory could not be completed; check local manifest, repository and scan limits.',
              file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
