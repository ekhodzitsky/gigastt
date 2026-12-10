#!/usr/bin/env python3
"""Build the same production-path probe in immutable base/candidate checkouts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from revision_build import build, executable_record, target_directory

ROOT = Path(__file__).resolve().parent.parent
TEST = 'inference::diarization::revision_probe::test_speaker_revision_probe'
ORACLE = 'inference::diarization::model_tests::test_speaker_quality_and_latency_against_cpu_oracle'
RESOURCE = 'inference::diarization::model_tests::test_speaker_resource_probe'


def run(*args, **kwargs):
    return subprocess.run(args, cwd=ROOT, check=True, text=True, **kwargs)


def revision(ref):
    return run('git', 'rev-parse', '--verify', f'{ref}^{{commit}}', capture_output=True).stdout.strip()


def run_candidate_model_checks(binary, expected_sha):
    """Run the original candidate checks from the already-built revision probe."""
    env = dict(os.environ)
    for name in ('POLYVOICE_SESSION_POOL_SIZE', 'POLYVOICE_INTRA_THREADS',
                 'LD_PRELOAD', 'LD_AUDIT', 'ORT_DYLIB_PATH',
                 'GIGASTT_SPEAKER_RESOURCE_BACKEND'):
        if name in env:
            raise ValueError(f'unexpected speaker check environment override: {name}')
    records = []
    for test, backend, log_name in (
            (ORACLE, None, 'speaker-performance.log'),
            (RESOURCE, 'production', 'speaker-resources-production.log'),
            (RESOURCE, 'legacy-tract', 'speaker-resources-legacy-tract.log')):
        test_env = dict(env)
        if backend is not None:
            test_env['GIGASTT_SPEAKER_RESOURCE_BACKEND'] = backend
        if hashlib.sha256(binary.read_bytes()).hexdigest() != expected_sha:
            raise ValueError('candidate speaker executable differs from build receipt')
        listing = subprocess.run([str(binary), test, '--ignored', '--exact', '--list'],
                                 cwd=ROOT, env=test_env, text=True, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, timeout=180, check=True)
        if [line.strip() for line in listing.stdout.splitlines() if line.strip()] != [
                f'{test}: test', '1 test, 0 benchmarks']:
            raise ValueError(f'missing or additional candidate speaker test: {test}')
        if hashlib.sha256(binary.read_bytes()).hexdigest() != expected_sha:
            raise ValueError('candidate speaker executable changed after listing')
        path = ROOT / log_name
        try:
            measured = subprocess.run([str(binary), test, '--ignored', '--exact',
                                       '--test-threads=1', '--nocapture'],
                                      cwd=ROOT, env=test_env, text=True, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, timeout=180, check=False)
        except subprocess.TimeoutExpired as error:
            partial = error.stdout or b''
            path.write_bytes(partial.encode() if isinstance(partial, str) else partial)
            raise
        path.write_text(measured.stdout)
        print(measured.stdout, end='' if measured.stdout.endswith('\n') else '\n', flush=True)
        measured.check_returncode()
        lines = measured.stdout.splitlines()
        if (lines.count('running 1 test') != 1
                or sum(line.startswith(f'test {test} ...') for line in lines) != 1
                or sum(line.startswith('test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured;')
                       for line in lines) != 1):
            raise ValueError(f'candidate speaker test did not complete exactly once: {test}')
        if hashlib.sha256(binary.read_bytes()).hexdigest() != expected_sha:
            raise ValueError('candidate speaker executable changed during test')
        records.append({'test': test, 'backend': backend, 'binary_sha256': expected_sha,
                        'log_sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True)
    parser.add_argument('--candidate', default='HEAD')
    parser.add_argument('--output', type=Path, default=ROOT / 'target/speaker-revisions')
    parser.add_argument('--candidate-model-checks', action='store_true',
                        help='Also run the original candidate oracle and resource checks')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    harness = (ROOT / 'scripts/speaker-revision-probe.rs').read_bytes()
    report = {'base_revision': revision(args.base), 'candidate_revision': revision(args.candidate),
              'harness_sha256': hashlib.sha256(harness).hexdigest(),
              'rustc': run('rustc', '--version', capture_output=True).stdout.strip(),
              'base': [], 'candidate': []}
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    # Both builds finish before timing. Copy the statically linked test executables
    # so Cargo rebuilding the second checkout cannot replace the first binary.
    with tempfile.TemporaryDirectory(prefix='gigastt-speaker-revisions-') as tmp:
        worktrees = []
        binaries = {}
        try:
            for label in ['base', 'candidate']:
                tree = Path(tmp) / label
                run('git', 'worktree', 'add', '--detach', str(tree), report[f'{label}_revision'])
                worktrees.append(tree)
                module = tree / 'crates/gigastt-core/src/inference/diarization.rs'
                probe = module.parent / 'speaker_revision_probe.rs'
                probe.write_bytes(harness)
                with module.open('a') as target:
                    target.write('\n#[cfg(all(test, feature = "file-decode", target_os = "linux"))]\n'
                                 '#[path = "speaker_revision_probe.rs"]\nmod revision_probe;\n')
                target_dir = target_directory(ROOT / 'target/speaker-builds', label,
                                              report[f'{label}_revision']) / report['harness_sha256']
                provenance = build(tree, target_dir,
                                   ['test', '-p', 'gigastt-core', '--release', '--locked',
                                    '--lib', '--no-run'], output / f'{label}-build.jsonl')
                if provenance['source_revision'] != report[f'{label}_revision']:
                    raise ValueError('source revision changed during comparison')
                provenance['injected_harness_sha256'] = report['harness_sha256']
                report.setdefault('builds', {})[label] = provenance
                (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
                tests = [a['path'] for a in provenance['executables'] if a['test']]
                if len(tests) != 1:
                    raise ValueError(f'expected one test executable for {label}, got {tests}')
                binary = Path(tmp) / f'{label}-probe'
                original = executable_record(tests[0], target_dir)
                if original['sha256'] != next(a['sha256'] for a in provenance['executables'] if a['test']):
                    raise ValueError('speaker executable changed after Cargo build')
                shutil.copy2(tests[0], binary)
                copied_sha = hashlib.sha256(binary.read_bytes()).hexdigest()
                if copied_sha != original['sha256']:
                    raise ValueError('copied speaker executable differs from Cargo artifact')
                provenance['measured_binary_sha256'] = copied_sha
                listing = run(str(binary), TEST, '--ignored', '--exact', '--list', capture_output=True)
                if f'{TEST}: test' not in listing.stdout.splitlines():
                    raise ValueError(f'missing revision probe in {label}')
                binaries[label] = binary
            if args.candidate_model_checks:
                report['candidate_model_checks'] = run_candidate_model_checks(
                    binaries['candidate'], report['builds']['candidate']['measured_binary_sha256'])
                (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
            for round_index in range(7):
                order = ['base', 'candidate'] if round_index % 2 == 0 else ['candidate', 'base']
                for label in order:
                    measured = subprocess.run([str(binaries[label]), TEST, '--ignored', '--exact',
                                               '--test-threads=1', '--nocapture'], cwd=ROOT,
                                              text=True, capture_output=True, timeout=180, check=False)
                    log = measured.stdout + measured.stderr
                    (output / f'{label}-{round_index}.log').write_text(log)
                    measured.check_returncode()
                    records = [json.loads(line.partition('speaker revision ')[2])
                               for line in log.splitlines() if 'speaker revision {' in line]
                    if len(records) != 1:
                        raise ValueError(f'missing or duplicate speaker measurement: {label}')
                    report[label].append(records[0])
                    print(f'{label} round {round_index + 1}: '
                          f'{records[0]["embedding_seconds"]:.4f} s, '
                          f'peak RSS {records[0]["peak_rss_kib"]} KiB', flush=True)
                    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
            run('cargo', 'run', '--quiet', '--locked', '--manifest-path',
                str(ROOT / 'scripts/performance-tools/Cargo.toml'), '--bin', 'performance-gates', '--', 'speaker-revisions',
                str(output / 'report.json'))
        finally:
            for tree in reversed(worktrees):
                run('git', 'worktree', 'remove', '--force', str(tree))


if __name__ == '__main__':
    main()
