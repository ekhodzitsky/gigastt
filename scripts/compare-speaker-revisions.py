#!/usr/bin/env python3
"""Build the same production-path probe in immutable base/candidate checkouts."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from revision_build import build, executable_record, target_directory

ROOT = Path(__file__).resolve().parent.parent
TEST = 'inference::diarization::revision_probe::test_speaker_revision_probe'


def run(*args, **kwargs):
    return subprocess.run(args, cwd=ROOT, check=True, text=True, **kwargs)


def revision(ref):
    return run('git', 'rev-parse', '--verify', f'{ref}^{{commit}}', capture_output=True).stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True)
    parser.add_argument('--candidate', default='HEAD')
    parser.add_argument('--output', type=Path, default=ROOT / 'target/speaker-revisions')
    parser.add_argument('--reuse-qualification-receipt', type=Path)
    parser.add_argument('--reuse-qualification-witness', type=Path)
    args = parser.parse_args()
    if bool(args.reuse_qualification_receipt) != bool(args.reuse_qualification_witness):
        parser.error('speaker reuse qualification requires both ordinary inputs')
    diagnostic = args.reuse_qualification_receipt is not None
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
                if diagnostic and label == 'candidate':
                    from speaker_reuse_provenance import build_speaker_role
                    provenance = build_speaker_role(tree, target_dir,
                                                    output / f'{label}-build.jsonl', injected=True)
                else:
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
                shutil.copy2(tests[0], binary)
                copied_sha = hashlib.sha256(binary.read_bytes()).hexdigest()
                if copied_sha != original['sha256']:
                    raise ValueError('copied speaker executable differs from Cargo artifact')
                provenance['measured_binary_sha256'] = copied_sha
                listing = run(str(binary), TEST, '--ignored', '--exact', '--list', capture_output=True)
                if f'{TEST}: test' not in listing.stdout.splitlines():
                    raise ValueError(f'missing revision probe in {label}')
                binaries[label] = binary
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
            run('python3', str(ROOT / 'scripts/performance-gates.py'), 'speaker-revisions',
                str(output / 'report.json'))
            if diagnostic:
                # Run extra processes only after the original measurement and gate,
                # while both exact revision worktrees and executable copies exist.
                (output / 'original-gate-passed.json').write_text(json.dumps({
                    'base_revision': report['base_revision'],
                    'candidate_revision': report['candidate_revision'],
                    'report_sha256': hashlib.sha256((output / 'report.json').read_bytes()).hexdigest(),
                }, indent=2) + '\n')
                from speaker_reuse_diagnostic import qualify
                qualify(json.loads(args.reuse_qualification_receipt.read_text()),
                        report['builds']['candidate'], binaries['candidate'],
                        json.loads(args.reuse_qualification_witness.read_text()),
                        output / 'reuse-qualification')
        finally:
            for tree in reversed(worktrees):
                run('git', 'worktree', 'remove', '--force', str(tree))


if __name__ == '__main__':
    main()
