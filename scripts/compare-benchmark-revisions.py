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
RETAINED_BENCHMARKS = frozenset({
    'ctc_beam', 'decode', 'file_scheduling', 'mel', 'raw_telephony',
    'resample', 'transcript_snapshot',
})
LEGACY_BENCHMARKS = RETAINED_BENCHMARKS | {'tokenizer'}


def declared_benchmark_targets(source):
    metadata = json.loads(subprocess.check_output(
        ['cargo', 'metadata', '--locked', '--no-deps', '--format-version', '1'],
        cwd=source, text=True))
    packages = [p for p in metadata['packages'] if p['name'] == 'gigastt-core']
    if len(packages) != 1:
        raise ValueError('missing/ambiguous gigastt-core package')
    names = [t['name'] for t in packages[0]['targets'] if t['kind'] == ['bench']]
    if len(names) != len(set(names)):
        raise ValueError('duplicate declared benchmark target')
    return set(names)


def benchmark_build_args(source, *, paired=None, shadow=None):
    args = ['bench', '-p', 'gigastt-core', '--locked', '--features',
            '__internals', '--no-run']
    if paired is not None and shadow is None:
        # Do not silently omit a newly introduced benchmark. Revisit this exact
        # inventory whenever either revision changes its benchmark targets.
        if declared_benchmark_targets(source) != LEGACY_BENCHMARKS:
            raise ValueError('declared benchmark target set differs from the paired inventory')
        for name in sorted(RETAINED_BENCHMARKS):
            args.extend(('--bench', name))
    return args


def benchmark_executables(record):
    benches = {}
    for artifact in record['executables']:
        if artifact['kind'] != ['bench']:
            continue
        name = artifact['target']
        if name in benches:
            raise ValueError(f'duplicate benchmark target: {name}')
        benches[name] = artifact['path']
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
    manifest = ROOT / 'scripts/tokenizer-tools/Cargo.toml'
    binary = ROOT / 'scripts/tokenizer-tools/target/release/tokenizer-comparison'
    if not binary.is_file():
        subprocess.run(['cargo', 'build', '--release', '--locked', '--manifest-path',
                        str(manifest), '--bin', 'tokenizer-comparison'], cwd=ROOT, check=True)
    command = [str(binary), 'measure', base, candidate, str(output)]
    for name, path in role_paths.items():
        command.extend(['--' + name.replace('_', '-'), str(path)])
    subprocess.run(command, cwd=ROOT, check=True)


def measure_benchmarks(records, base_source, candidate_source, reports, *,
                       paired=None, shadow=None):
    base_benches = benchmark_executables(records['base'])
    candidate_benches = benchmark_executables(records['candidate'])
    if base_benches.keys() != candidate_benches.keys():
        raise ValueError('benchmark target sets differ between revisions')

    if paired is not None and shadow is None:
        if base_benches.keys() != RETAINED_BENCHMARKS:
            raise ValueError('built benchmark target set differs from the paired inventory')
    else:
        if 'tokenizer' not in base_benches:
            raise ValueError('missing tokenizer benchmark executable')
        base_tokenizer = (base_benches.pop('tokenizer'), base_source)
        candidate_tokenizer = (candidate_benches.pop('tokenizer'), candidate_source)
        # Historical reports remain reproducible. Production explicitly
        # selects the paired method before any measurements.
        measure_tokenizer_shadow(base_tokenizer, candidate_tokenizer,
                                 reports if paired is None else shadow)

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
            # Preflight both manifests before spending time on either build.
            build_args = {label: benchmark_build_args(source, paired=paired, shadow=shadow)
                          for label, source, _ in sources}
            for label, source, revision in sources:
                target = target_directory(ROOT / 'target/benchmark-builds', label, revision)
                records[label] = build(source, target, build_args[label],
                                       reports / f'{label}-build.jsonl')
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
