#!/usr/bin/env python3
"""Run Criterion on separately compiled base/candidate revisions; share only measurements."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

from revision_build import build, executable_record, target_directory

ROOT = Path(__file__).resolve().parent.parent


def benchmark_executables(record):
    benches = {}
    for artifact in record['executables']:
        if artifact['kind'] != ['bench']:
            continue
        name = artifact['target']
        if name in benches:
            raise ValueError(f'duplicate benchmark target: {name}')
        benches[name] = artifact['path']
    if 'tokenizer' not in benches:
        raise ValueError('missing tokenizer benchmark executable')
    return benches


def measure_pair(first, second, reports, *, short_tokenizer=False):
    env = {**os.environ, 'CRITERION_HOME': str(reports)}
    selection = ['--exact', 'tokenizer_decode/decode_64_ids'] if short_tokenizer else []
    for (binary, source), operation in [(first, '--save-baseline'), (second, '--baseline')]:
        subprocess.run([binary, '--bench', '--noplot', operation, 'main', *selection],
                       cwd=source, env=env, check=True)


def measure_tokenizer_shadow(base, candidate, reports):
    measure_pair(base, candidate, reports)
    measure_pair(candidate, base, reports / 'order-check' / 'reverse',
                 short_tokenizer=True)
    measure_pair(base, base, reports / 'order-check' / 'control',
                 short_tokenizer=True)


def measure_paired_tokenizer(base, candidate, output, **role_paths):
    from tokenizer_comparison import measure
    return measure(base, candidate, output, **role_paths)


def measure_benchmarks(records, base_source, candidate_source, reports, *,
                       paired=None, shadow=None):
    base_benches = benchmark_executables(records['base'])
    candidate_benches = benchmark_executables(records['candidate'])
    if base_benches.keys() != candidate_benches.keys():
        raise ValueError('benchmark target sets differ between revisions')

    base_tokenizer = (base_benches.pop('tokenizer'), base_source)
    candidate_tokenizer = (candidate_benches.pop('tokenizer'), candidate_source)
    if paired is None:
        # Historical reports remain reproducible. Production explicitly
        # selects the paired method before any measurements.
        measure_tokenizer_shadow(base_tokenizer, candidate_tokenizer, reports)
    elif shadow is not None:
        measure_tokenizer_shadow(base_tokenizer, candidate_tokenizer, shadow)

    for name in sorted(base_benches):
        measure_pair((base_benches[name], base_source),
                     (candidate_benches[name], candidate_source), reports)

    if paired is not None:
        measure_paired_tokenizer(
            records['base']['source_revision'], records['candidate']['source_revision'],
            paired, base_source=base_source, candidate_source=candidate_source,
            base_target=Path(records['base']['target_dir']),
            candidate_target=Path(records['candidate']['target_dir']))


def separate_empty_directories(*directories):
    paths = [Path(directory).resolve() for directory in directories if directory is not None]
    for index, path in enumerate(paths):
        if path.exists() and (not path.is_dir() or any(path.iterdir())):
            raise ValueError('benchmark comparison requires empty measurement directories')
        for other in paths[:index]:
            if path.is_relative_to(other) or other.is_relative_to(path):
                raise ValueError('benchmark measurement directories must be separate')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True)
    parser.add_argument('--tokenizer-paired-dir', type=Path,
                        help='select the qualified paired tokenizer measure')
    parser.add_argument('--tokenizer-shadow-dir', type=Path,
                        help='optional historical tokenizer diagnostics (not a gate)')
    args = parser.parse_args()
    if args.tokenizer_shadow_dir is not None and args.tokenizer_paired_dir is None:
        raise ValueError('tokenizer shadow requires explicit paired measurement')
    base = subprocess.check_output(['git', 'rev-parse', '--verify', f'{args.base}^{{commit}}'],
                                   cwd=ROOT, text=True).strip()
    candidate = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    reports = Path(os.environ['CRITERION_HOME']).resolve()
    paired = args.tokenizer_paired_dir.resolve() if args.tokenizer_paired_dir else None
    shadow = args.tokenizer_shadow_dir.resolve() if args.tokenizer_shadow_dir else None
    separate_empty_directories(reports, paired, shadow)
    reports.mkdir(parents=True, exist_ok=True)
    records = {}
    with tempfile.TemporaryDirectory(prefix='gigastt-benchmark-revisions-') as tmp:
        base_source, candidate_source = Path(tmp) / 'base', Path(tmp) / 'candidate'
        sources = [('base', base_source, base), ('candidate', candidate_source, candidate)]
        created = []
        try:
            # The overlay builder must never modify the actual checkout, even
            # on a failure. Both role sources are disposable detached trees.
            for _, source, revision in sources:
                subprocess.run(['git', 'worktree', 'add', '--detach', str(source), revision],
                               cwd=ROOT, check=True)
                created.append(source)
            for label, source, revision in sources:
                target = target_directory(ROOT / 'target/benchmark-builds', label, revision)
                records[label] = build(source, target,
                                       ['bench', '-p', 'gigastt-core', '--locked', '--features',
                                        '__internals', '--no-run'], reports / f'{label}-build.jsonl')
                if records[label]['source_revision'] != revision:
                    raise ValueError('source revision changed during comparison')
            (reports / 'build-provenance.json').write_text(json.dumps(records, indent=2) + '\n')
            measure_benchmarks(records, base_source, candidate_source, reports,
                               paired=paired, shadow=shadow)

            for record in records.values():
                for artifact in record['executables']:
                    if executable_record(artifact['path'], record['target_dir'])['sha256'] != artifact['sha256']:
                        raise ValueError('benchmark executable changed after provenance capture')
        finally:
            for source in reversed(created):
                subprocess.run(['git', 'worktree', 'remove', '--force', str(source)],
                               cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
