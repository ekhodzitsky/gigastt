#!/usr/bin/env python3
"""Fail closed on missing measurements, regressions, or unverified release commits."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys

REQUIRED_JOBS = {'Format', 'Clippy', 'Unit Tests', 'Model smoke',
                 'Speaker performance', 'ASR performance', 'Benchmarks (regression gate)',
                 'Quality Gate (WER/RTF/RSS)'}


def number(value, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'invalid measurement: {value!r}')
    if positive and value <= 0:
        raise ValueError(f'nonpositive measurement: {value}')
    return value


CRITERION_REGRESSION_LIMIT = 0.05

# Frozen existing measured cases and executable coverage. New comparable
# cases may be added, but removing both measurements must not silently pass.
NON_TOKENIZER_CASES = frozenset({
    'decode_audio/g711_alaw_wav_8k',
    'decode_audio/g711_mulaw_wav_8k',
    'decode_audio/g722_wav_3s',
    'decode_audio/pcm16_wav_3s',
    'decode_telephony_raw/raw_g722_3s',
    'decode_telephony_raw/raw_pcmu_8k',
    'mel_spectrogram/1s_16khz',
    'mel_spectrogram/1s_16khz_reused',
    'mel_spectrogram/5s_16khz',
    'mel_spectrogram/5s_16khz_reused',
    'resample/48k_to_16k_1s',
    'resample/8k_to_16k_1s',
})
BENCHMARK_TARGETS = frozenset({
    'ctc_beam', 'decode', 'file_scheduling', 'mel', 'raw_telephony',
    'resample', 'tokenizer', 'transcript_snapshot',
})


def criterion_interval(benchmark):
    try:
        for version in ['main', 'new']:
            estimate = json.loads((benchmark / version / 'estimates.json').read_text())
            number(estimate['mean']['point_estimate'], positive=True)
        change = json.loads((benchmark / 'change/estimates.json').read_text())
        interval = change['mean']['confidence_interval']
        lower = number(interval['lower_bound'])
        upper = number(interval['upper_bound'])
        if lower > upper or lower <= -1:
            raise ValueError('invalid confidence interval')
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f'invalid or missing benchmark data for {benchmark}: {error}') from error
    return lower, upper


def criterion_benchmarks(root):
    root = Path(root)
    order_reports = root / 'order-check'
    baseline = {p.parent.parent for p in root.glob('**/main/estimates.json')
                if not p.is_relative_to(order_reports)}
    current = {p.parent.parent for p in root.glob('**/new/estimates.json')
               if not p.is_relative_to(order_reports)}
    if not baseline or baseline != current:
        raise ValueError(f'missing benchmark measurements: baseline-only={baseline-current}, current-only={current-baseline}')
    return baseline


def check_criterion(root):
    root = Path(root)
    baseline = criterion_benchmarks(root)
    regressions = []
    for benchmark in sorted(baseline):
        lower, _ = criterion_interval(benchmark)
        if lower > CRITERION_REGRESSION_LIMIT:
            regressions.append(f'{benchmark.relative_to(root)}: lower confidence bound +{lower:.1%}')
    if regressions:
        raise ValueError('performance regressions above 5%:\n' + '\n'.join(regressions))
    return len(baseline)


def check_tokenizer_order(root):
    tokenizer = Path('tokenizer_decode/decode_64_ids')
    order_reports = Path(root) / 'order-check'
    control_lower, control_upper = criterion_interval(order_reports / 'control' / tokenizer)
    limit = CRITERION_REGRESSION_LIMIT
    if control_lower < -limit or control_upper > limit:
        raise ValueError(f'unstable tokenizer measurement: same-binary interval '
                         f'[{control_lower:+.2%}, {control_upper:+.2%}] exceeds ±{limit:.0%}')

    _, reverse_upper = criterion_interval(order_reports / 'reverse' / tokenizer)
    # The reverse run reports base/candidate; the ratio's upper bound
    # becomes the lower bound after inversion into candidate/base.
    if reverse_upper < 1 / (1 + limit) - 1:
        candidate_lower = 1 / (1 + reverse_upper) - 1
        raise ValueError(f'tokenizer regression in reverse run: lower confidence bound '
                         f'{candidate_lower:+.2%} exceeds {limit:.0%}')


def benchmark_source_tree(revision):
    return subprocess.check_output(
        ['git', 'rev-parse', '--verify', f'{revision}^{{tree}}'],
        cwd=Path(__file__).resolve().parent.parent, text=True).strip()


def validate_benchmark_provenance(root, base, candidate, *, retained_only=False):
    """Bind the ordinary measurements to both exact independent build sets."""
    try:
        records = json.loads((root / 'build-provenance.json').read_text())
        if set(records) != {'base', 'candidate'}:
            raise ValueError('invalid comparison provenance sides')
        required = BENCHMARK_TARGETS - {'tokenizer'} if retained_only else BENCHMARK_TARGETS
        targets = []
        names_by_side = []
        for side, revision in [('base', base), ('candidate', candidate)]:
            record = records[side]
            if (record['source_revision'] != revision
                    or record['source_tree'] != benchmark_source_tree(revision)
                    or record['tracked_diff_sha256'] != hashlib.sha256(b'').hexdigest()):
                raise ValueError(f'invalid {side} benchmark source identity')
            target = Path(record['target_dir']).resolve(strict=True)
            expected_target = (root.parent / 'benchmark-builds' / side / revision).resolve()
            if target != expected_target:
                raise ValueError(f'{side} benchmark target does not match its revision')
            targets.append(target)
            names = set()
            paths = set()
            for artifact in record['executables']:
                if artifact['kind'] != ['bench']:
                    if retained_only:
                        raise ValueError(f'unexpected {side} non-benchmark executable')
                    continue
                name = artifact['target']
                if name in names:
                    raise ValueError(f'duplicate {side} benchmark target')
                names.add(name)
                path = Path(artifact['path']).resolve(strict=True)
                if not path.is_relative_to(target):
                    raise ValueError(f'{side} benchmark outside its target')
                if retained_only and path in paths:
                    raise ValueError(f'ambiguous {side} benchmark executable path')
                paths.add(path)
                with path.open('rb') as binary:
                    if hashlib.file_digest(binary, 'sha256').hexdigest() != artifact['sha256']:
                        raise ValueError(f'{side} benchmark executable changed')
            if not required <= names:
                raise ValueError(f'missing {side} benchmark targets: {required-names}')
            if retained_only and names != required:
                raise ValueError(f'unexpected {side} benchmark targets: {names-required}')
            names_by_side.append(names)
        if (targets[0].is_relative_to(targets[1]) or targets[1].is_relative_to(targets[0])
                or names_by_side[0] != names_by_side[1]):
            raise ValueError('benchmark target sets must be independent and comparable')
    except (OSError, KeyError, TypeError, ValueError, subprocess.CalledProcessError) as error:
        raise ValueError(f'invalid or missing benchmark provenance: {error}') from error


def validate_paired_tokenizer(output, base, candidate):
    # Historical report verification does not require the new module or its
    # runner. Only the explicit production mode invokes the paired validator.
    from tokenizer_comparison import validate
    return validate(output, base, candidate)


def check_paired_criterion(root, paired, base, candidate, *, retained_only=False):
    root, paired = Path(root).resolve(), Path(paired).resolve()
    if (not re.fullmatch(r'[0-9a-f]{40}', base)
            or not re.fullmatch(r'[0-9a-f]{40}', candidate) or base == candidate):
        raise ValueError('expected distinct full comparison revisions')
    if root.is_relative_to(paired) or paired.is_relative_to(root):
        raise ValueError('paired and ordinary measurement directories must be separate')
    # Legacy tokenizer data is a separate shadow, not an alternative primary
    # measurement or a way to override a failed paired check.
    if (root / 'order-check').exists() or any(root.glob('**/tokenizer_decode')):
        raise ValueError('legacy tokenizer measurements mixed into paired gate')
    benchmarks = criterion_benchmarks(root)
    names = {str(b.relative_to(root)) for b in benchmarks}
    if missing := NON_TOKENIZER_CASES - names:
        raise ValueError(f'missing required non-tokenizer measurements: {sorted(missing)}')
    count = check_criterion(root)
    validate_benchmark_provenance(root, base, candidate, retained_only=retained_only)
    validate_paired_tokenizer(paired, base, candidate)
    return count + 2

def latest_main_run(runs, commit):
    matches = [run for run in runs if run['head_sha'] == commit and run['event'] in {'push', 'workflow_dispatch'}
               and run['head_branch'] == 'main']
    if not matches:
        raise ValueError(f'no main CI run for release commit {commit}')
    return max(matches, key=lambda run: (run['id'], run.get('run_attempt', 1)))


def check_speaker_revisions(report):
    """Compare separate base/candidate processes, including each linked runtime."""
    limits = {'load_seconds': 1.20, 'embedding_seconds': 1.20,
              'offline_seconds': 1.20, 'streaming_seconds': 1.20,
              'rss_kib': 1.10, 'peak_rss_kib': 1.10}
    try:
        base, candidate = report['base'], report['candidate']
        if len(base) != 7 or len(candidate) != 7:
            raise ValueError('require seven complete paired speaker measurements')
        reference = base[0]
        for sample in base + candidate:
            for key in limits:
                number(sample[key], positive=True)
            if sample['peak_rss_kib'] < sample['rss_kib']:
                raise ValueError('peak RSS below current RSS')
            for key in ['model_sha256', 'fixture_sha256', 'pool_size', 'logical_cpus']:
                if sample[key] != reference[key]:
                    raise ValueError(f'incomparable speaker protocol: {key}')
            if sample['pool_size'] != 4 or number(sample['logical_cpus'], positive=True) < 1:
                raise ValueError('invalid speaker pool/CPU configuration')
            hashes = [sample['model_sha256'], *sample['fixture_sha256']]
            if len(hashes) != 4 or not all(re.fullmatch(r'[0-9a-f]{64}', h) for h in hashes):
                raise ValueError('missing speaker asset fingerprints')
            vectors = sample['embeddings']
            if len(vectors) != 3 or any(len(v) != 256 for v in vectors):
                raise ValueError('missing speaker embeddings')
            for actual, expected in zip(vectors, reference['embeddings']):
                if any(abs(number(a) - number(b)) >= 0.001 for a, b in zip(actual, expected)):
                    raise ValueError('speaker embedding quality regression')
            for key in ['offline_turns', 'streaming_turns']:
                turns = sample[key]
                if not turns or turns != reference[key]:
                    raise ValueError(f'speaker quality changed: {key}')
                for start, end, speaker in turns:
                    if number(start) < 0 or number(end) <= start or number(speaker) < 0:
                        raise ValueError('invalid speaker turn')
        ratios = {key: statistics.median(c[key] / b[key] for b, c in zip(base, candidate))
                  for key in limits}
        failures = [f'{key}: {ratios[key]:.3f}x (limit {limit:.2f}x)'
                    for key, limit in limits.items() if ratios[key] > limit]
        if failures:
            raise ValueError('speaker revision regressions: ' + ', '.join(failures))
        return ratios
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError(f'missing or invalid speaker revision data: {error}') from error


def check_release(runs, jobs, commit):
    run = latest_main_run(runs, commit)
    if run['status'] != 'completed' or run['conclusion'] != 'success':
        raise ValueError(f'latest CI for {commit} must complete successfully before release')
    succeeded = {job['name'] for job in jobs if job['conclusion'] == 'success'}
    if missing := REQUIRED_JOBS - succeeded:
        raise ValueError('required release gates missing or unsuccessful: ' + ', '.join(sorted(missing)))
    return run['id']


def api_pages(endpoint, key):
    # gh handles authentication; pagination prevents unrelated jobs hiding gates.
    result = subprocess.check_output(['gh', 'api', '--paginate', '--slurp', endpoint], text=True)
    return [item for page in json.loads(result) for item in page[key]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('criterion', help='historical Criterion reports').add_argument('directory', type=Path)
    paired = sub.add_parser('criterion-paired', help='required production comparison')
    paired.add_argument('directory', type=Path)
    paired.add_argument('tokenizer_directory', type=Path)
    paired.add_argument('--base', required=True)
    paired.add_argument('--candidate', required=True)
    paired.add_argument('--retained-only', action='store_true',
                        help='require exactly the seven non-tokenizer executables (no shadow build)')
    sub.add_parser('speaker-revisions').add_argument('report', type=Path)
    sub.add_parser('release').add_argument('commit')
    args = parser.parse_args()
    if args.command == 'criterion':
        count = check_criterion(args.directory)
        check_tokenizer_order(args.directory)
        print(f'Validated {count} benchmark comparisons and tokenizer order controls')
    elif args.command == 'criterion-paired':
        count = check_paired_criterion(args.directory, args.tokenizer_directory,
                                        args.base, args.candidate, retained_only=args.retained_only)
        print(f'Validated {count} benchmark comparisons and paired tokenizer controls')
    elif args.command == 'speaker-revisions':
        print(json.dumps(check_speaker_revisions(json.loads(args.report.read_text())), indent=2))
    else:
        repo = os.environ['GITHUB_REPOSITORY']
        runs = api_pages(f'repos/{repo}/actions/workflows/ci.yml/runs?head_sha={args.commit}&per_page=100', 'workflow_runs')
        run = latest_main_run(runs, args.commit)
        jobs = api_pages(f'repos/{repo}/actions/runs/{run["id"]}/attempts/{run.get("run_attempt", 1)}/jobs?per_page=100', 'jobs')
        print(f'Release commit {args.commit} validated by CI run {check_release(runs, jobs, args.commit)}')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(f'performance/release gate failed: {error}')
