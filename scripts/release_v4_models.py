#!/usr/bin/env python3
"""Authenticate the exact combined FP32 model release, keeping it draft until complete."""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import urllib.parse

from package_v4_rnnt import qualified_plan, install_archive, verify_signature, regular_reader
from package_v4_profiles import catalogue_plan, install_bundle, read_index

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'models/v4-release-manifest.json'
BENCHMARK = ROOT / 'models/v4-release-benchmark.json'
RNNT_CATALOGUE = ROOT / 'models/gigaam-v4-rnnt-fp32-cpu-v1.json'
PUBLIC_KEY = ROOT / 'models/gigastt-release-minisign.pub'
RNNT = 'gigaam-v4-rnnt-fp32-cpu-v1'
SUPPLEMENTAL = (
    'gigaam-v4-ctc-fp32-cpu-v1',
    'gigaam-multilingual-v2-rnnt-fp32-cpu-file-v1',
    'gigaam-multilingual-v2-rnnt-fp32-cpu-native-v1',
    'gigaam-v4-vad-fp32-cpu-v1',
)
MODEL_CATALOGUE_ASSET = 'V4-MODEL-CATALOGUE.json'
BENCHMARK_ASSET = 'V4-BENCHMARK-RECEIPT.json'
MODEL_SUMS = 'V4-MODEL-SHA256SUMS.txt'
MAX_ASSET_BYTES = 2 * 1024**3
MAX_METADATA_BYTES = 1024 * 1024
CHUNK = 1024 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False) + '\n').encode()


def strict_json(raw):
    def pairs(fields):
        result = {}
        for key, value in fields:
            require(key not in result, 'Duplicate JSON key')
            result[key] = value
        return result
    return json.loads(raw, object_pairs_hook=pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Nonfinite JSON')))


def read_metadata(path):
    with regular_reader(path) as stream:
        raw = stream.read(MAX_METADATA_BYTES + 1)
    require(len(raw) <= MAX_METADATA_BYTES, 'Oversized release metadata')
    return raw


def digest(path):
    with regular_reader(path) as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def exact_fields(obj, names, label):
    require(isinstance(obj, dict) and set(obj) == set(names), f'Invalid {label} schema')


def sha_value(value):
    require(isinstance(value, str) and bool(re.fullmatch('[0-9a-f]{64}', value)), 'Invalid SHA-256')
    return value


def content_pin(obj, expected_name):
    exact_fields(obj, ('name', 'bytes', 'sha256'), 'asset pin')
    require(obj['name'] == expected_name and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', expected_name),
            'Unexpected or invalid release asset name')
    require(type(obj['bytes']) is int and 0 < obj['bytes'] <= MAX_ASSET_BYTES, 'Invalid asset size')
    sha_value(obj['sha256'])
    return obj


def validate_benchmark(raw, manifest):
    expected = manifest['benchmark']
    exact_fields(expected, ('status', 'matrix_sha256', 'report_sha256'), 'benchmark binding')
    require(expected['status'] == 'complete', 'Final benchmark receipt is not complete')
    require(hashlib.sha256(raw).hexdigest() == sha_value(expected['report_sha256']),
            'Public benchmark receipt SHA-256 mismatch')
    receipt = strict_json(raw)
    exact_fields(receipt, ('schema', 'status', 'matrix_sha256', 'private_report_sha256',
                           'planned_actual_requests', 'valid_attempt_records', 'successful_requests',
                           'failed_requests', 'technical_rows_with_issues', 'precision_scope'), 'public benchmark receipt')
    require(type(receipt['schema']) is int and receipt['schema'] == 1
            and receipt['status'] == 'COMPLETE_FROZEN_MATRIX_REPORT'
            and receipt['precision_scope'] == 'v4_fp32_only_legacy_int8_comparison',
            'Unknown or incomplete benchmark receipt')
    require(sha_value(expected['matrix_sha256']) == sha_value(receipt['matrix_sha256']),
            'Benchmark matrix identity mismatch')
    sha_value(receipt['private_report_sha256'])
    counts = [receipt[k] for k in ('planned_actual_requests', 'valid_attempt_records',
                                   'successful_requests', 'failed_requests', 'technical_rows_with_issues')]
    require(all(type(x) is int and x >= 0 for x in counts)
            and counts[0] > 0 and counts[0] == counts[1] == counts[2] + counts[3]
            and counts[4] <= counts[1], 'Benchmark request accounting incomplete')


def validate_manifest(manifest, benchmark_bytes, tag):
    exact_fields(manifest, ('schema', 'application_tag', 'benchmark', 'bundles'), 'combined release')
    require(type(manifest['schema']) is int and manifest['schema'] == 1
            and manifest['application_tag'] == tag
            and bool(re.fullmatch(r'v[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?', tag)),
            'Combined release tag/schema mismatch')
    validate_benchmark(benchmark_bytes, manifest)
    bundles = manifest['bundles']
    require(isinstance(bundles, list) and [x.get('id') for x in bundles if isinstance(x, dict)] == [RNNT, *SUPPLEMENTAL]
            and len(bundles) == 5, 'Missing, mixed or reordered qualified bundle inventory')
    first = bundles[0]
    exact_fields(first, ('id', 'catalogue_sha256', 'archive'), 'RNNT bundle')
    cat, _ = qualified_plan()
    require(sha_value(first['catalogue_sha256']) == digest(RNNT_CATALOGUE) and cat['id'] == RNNT,
            'Untrusted RNNT catalogue')
    pins = [content_pin(first['archive'], cat['archive'])]
    for config, bundle in zip(bundles[1:], SUPPLEMENTAL, strict=True):
        exact_fields(config, ('id', 'trusted_plan_sha256', 'index', 'volumes'), 'supplemental bundle')
        plan = catalogue_plan(bundle)
        require(sha_value(config['trusted_plan_sha256']) == plan.trusted_plan_sha256,
                'Untrusted supplemental closure')
        pins.append(content_pin(config['index'], bundle + '-index.json'))
        require(isinstance(config['volumes'], list) and len(config['volumes']) == len(plan.volumes),
                'Missing supplemental volume')
        pins.extend(content_pin(pin, vol.name) for pin, vol in zip(config['volumes'], plan.volumes, strict=True))
    out = {p['name']: p for p in pins}
    require(len(out) == len(pins) == 12, 'Duplicate model asset identity')
    return out


def read_release(tag):
    manifest_raw = read_metadata(MANIFEST)
    benchmark_raw = read_metadata(BENCHMARK)
    manifest = strict_json(manifest_raw)
    assets = validate_manifest(manifest, benchmark_raw, tag)
    return manifest, manifest_raw, benchmark_raw, assets


def check_draft(release, assets, tag, expected, *, prior=None, draft_id=None):
    require(type(release.get('id')) is int and release['id'] > 0
            and release.get('tag_name') == tag and release.get('draft') is True,
            'Expected one matching unpublished draft')
    if draft_id is not None:
        require(release['id'] == draft_id, 'Draft release identity changed')
    require(isinstance(assets, list) and len(assets) == len(expected), 'Missing or extra draft assets')
    result = {}
    ids = set()
    for asset in assets:
        name = asset.get('name')
        require(name in expected and name not in result, 'Missing, extra or duplicate draft asset name')
        pin = expected[name]
        identity = asset.get('id')
        require(type(identity) is int and identity > 0 and identity not in ids, 'Invalid/duplicate draft asset ID')
        require(asset.get('state') == 'uploaded' and asset.get('size') == pin['bytes']
                and asset.get('digest') == 'sha256:' + pin['sha256'], 'Draft asset size/digest/state mismatch')
        ids.add(identity)
        result[name] = {'id': identity, **pin}
    if prior is not None:
        require(all(result.get(name) == pin for name, pin in prior.items()), 'Previously verified draft asset changed')
    return result


def application_asset_names(tag):
    version = tag.removeprefix('v')
    os_targets = ('aarch64-apple-darwin', 'x86_64-unknown-linux-gnu',
                  'aarch64-unknown-linux-gnu', 'x86_64-pc-windows-msvc')
    linux = ('x86_64-unknown-linux-gnu', 'aarch64-unknown-linux-gnu')
    binaries = {f'gigastt-{version}-{t}.tar.gz' for t in os_targets}
    binaries |= {f'gigastt-ffi-{version}-{t}.tar.gz' for t in linux}
    binaries |= {f'gigastt-{version}-offline-{t}.tar.gz' for t in linux}
    binaries |= {f'gigastt_{version}_amd64.deb', f'gigastt-model-int8_{version}_all.deb'}
    signed = binaries | {'SHA256SUMS.txt', f'gigastt-{version}.cdx.json'}
    return signed | {name + '.sha256' for name in binaries} | {name + '.minisig' for name in signed}


def file_pin(path):
    require(stat.S_ISREG(path.lstat().st_mode), 'Non-regular release asset')
    return content_pin({'name': path.name, 'bytes': path.stat().st_size, 'sha256': digest(path)}, path.name)


def local_application_assets(dist, tag):
    names = application_asset_names(tag)
    require({p.name for p in Path(dist).iterdir()} == names, 'Incomplete or extra application asset set')
    return {name: file_pin(Path(dist) / name) for name in sorted(names)}


def require_signing_key(env):
    key = env.get('MINISIGN_SECRET_KEY')
    require(isinstance(key, str) and bool(key.strip()), 'Production minisign key required for combined release')
    return key


def subprocess_env(*, network=False):
    # Keep secrets out of subprocess environments (the password is stdin only).
    blocked = ('MINISIGN_', 'GITHUB_TOKEN', 'GH_TOKEN')
    env = {k: v for k, v in os.environ.items() if not k.startswith(blocked)}
    if network:
        env['GH_TOKEN'] = os.environ['GH_TOKEN']
    return env


def github_json(endpoint):
    raw = subprocess.check_output(['gh', 'api', '--method', 'GET', '-H', 'X-GitHub-Api-Version: 2022-11-28',
                                   '--paginate', '--slurp', endpoint],
                                  env=subprocess_env(network=True), timeout=120)
    data = strict_json(raw)
    require(isinstance(data, list) and all(isinstance(page, list) for page in data), 'Invalid GitHub asset response')
    return [item for page in data for item in page]


def gh_repository():
    repo = os.environ['GITHUB_REPOSITORY']
    require(bool(re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repo)), 'Invalid repository identity')
    return repo


class GithubDraft:
    def __init__(self, repo, tag):
        self.repo, self.tag = repo, tag

    def remote_tag(self, commit):
        tag = 'refs/tags/' + self.tag
        raw = subprocess.check_output(['git', 'ls-remote', 'origin', tag, tag + '^{}'],
                                      env=subprocess_env(), text=True, timeout=60)
        refs = dict((ref, value) for value, ref in (row.split() for row in raw.splitlines()))
        require(refs.get(tag + '^{}', refs.get(tag)) == commit, 'Release tag no longer identifies validated source')

    def get(self):
        releases = github_json(f'repos/{self.repo}/releases?per_page=100')
        matches = [r for r in releases if r.get('tag_name') == self.tag]
        require(len(matches) == 1 and matches[0].get('draft') is True, 'Exact combined draft absent or already published')
        release = matches[0]
        require(type(release.get('id')) is int and release['id'] > 0, 'Invalid draft ID')
        return release, github_json(f'repos/{self.repo}/releases/{release["id"]}/assets?per_page=100')

    def download(self, asset, path):
        # Download by exact checked asset ID, not a caller-controlled URL. Bound
        # bytes while streaming and validate independent compressed pin.
        require(type(asset['id']) is int and asset['id'] > 0, 'Invalid asset download ID')
        command = ['timeout', '--kill-after=5', '900', 'gh', 'api', '--method', 'GET', '-H', 'Accept: application/octet-stream',
                   '-H', 'X-GitHub-Api-Version: 2022-11-28',
                   f'repos/{self.repo}/releases/assets/{asset["id"]}']
        h = hashlib.sha256();total = 0
        with tempfile.TemporaryFile() as errors, path.open('xb') as output:
            child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors,
                                     env=subprocess_env(network=True))
            try:
                while block := child.stdout.read(CHUNK):
                    total += len(block)
                    require(total <= asset['bytes'], 'Downloaded asset exceeded pinned length')
                    h.update(block);output.write(block)
                require(child.wait(timeout=120) == 0, 'GitHub asset download failed')
            finally:
                if child.poll() is None:
                    child.kill();child.wait(timeout=10)
                child.stdout.close()
        require(total == asset['bytes'] and h.hexdigest() == asset['sha256'], 'Downloaded asset integrity mismatch')

    def upload(self, release_id, path, pin):
        # No redirects and no tag-based asset upload: target the exact draft ID.
        require(file_pin(path) == pin, 'Upload file changed before transmission')
        token = os.environ['GH_TOKEN']
        query = urllib.parse.urlencode({'name': pin['name']})
        url = f'/repos/{self.repo}/releases/{release_id}/assets?{query}'
        conn = http.client.HTTPSConnection('uploads.github.com', timeout=120)
        try:
            with regular_reader(path) as source:
                conn.request('POST', url, body=source,
                             headers={'Authorization': 'Bearer ' + token, 'Content-Type': 'application/octet-stream',
                                      'Content-Length': str(pin['bytes']), 'Accept': 'application/vnd.github+json',
                                      'X-GitHub-Api-Version': '2022-11-28', 'User-Agent': 'gigastt-release'})
            response = conn.getresponse();raw = response.read(MAX_METADATA_BYTES + 1)
            require(response.status == 201 and len(raw) <= MAX_METADATA_BYTES, 'Draft upload failed; remains unpublished')
            value = strict_json(raw)
            require(value.get('name') == pin['name'] and value.get('size') == pin['bytes']
                    and value.get('digest') == 'sha256:' + pin['sha256'], 'Uploaded asset identity mismatch')
            return value['id']
        finally:
            conn.close()

    def publish(self, release_id, prerelease):
        # The only publication operation; caller has already checked the
        # complete exact asset set and same draft/source IDs immediately before it.
        raw = subprocess.check_output(['gh', 'api', '--method', 'PATCH', '-H', 'X-GitHub-Api-Version: 2022-11-28',
                                       f'repos/{self.repo}/releases/{release_id}',
                                       '-F', 'draft=false', '-F', f'prerelease={str(prerelease).lower()}'],
                                      env=subprocess_env(network=True), timeout=120)
        result = strict_json(raw)
        require(result.get('id') == release_id and result.get('tag_name') == self.tag
                and result.get('draft') is False, 'Publication response did not confirm exact release')


def assert_index(bundle, directory):
    plan = catalogue_plan(bundle['id'])
    index_path = directory / bundle['index']['name']
    index = read_index(plan, index_path, bundle['index']['sha256'])
    require(index['volumes'] == bundle['volumes'], 'Release catalogue/index volume pins differ')
    return plan, index_path


def verify_model_closure(github, manifest, assets):
    checks = {}
    for bundle in manifest['bundles']:
        # One bundle at a time; disposable downloads/installs only.
        with tempfile.TemporaryDirectory(prefix='gigastt-v4-verify-') as work:
            work = Path(work)
            if bundle['id'] == RNNT:
                pin = bundle['archive']
                archive = work / pin['name'];github.download(assets[pin['name']], archive)
                _, plan = qualified_plan()
                install_archive(archive, pin['sha256'], work / 'installed', plan)
            else:
                pins = [bundle['index'], *bundle['volumes']]
                for pin in pins:
                    github.download(assets[pin['name']], work / pin['name'])
                plan, index = assert_index(bundle, work)
                install_bundle(plan, index, bundle['index']['sha256'], work / 'installed')
            checks[bundle['id']] = 'exact trusted installer closure verified'
    return checks


def verify_source(commit, expected_manifest, raw):
    actual = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True, timeout=10).strip()
    require(actual == commit and hashlib.sha256(raw).hexdigest() == sha_value(expected_manifest),
            'Checked-out release source or source manifest identity mismatch')


def verify_stage(github, tag, commit, expected_manifest, output):
    manifest, raw, _, pins = read_release(tag)
    verify_source(commit, expected_manifest, raw)
    github.remote_tag(commit)
    release, objects = github.get()
    assets = check_draft(release, objects, tag, pins)
    checks = verify_model_closure(github, manifest, assets)
    github.remote_tag(commit)
    check_draft(*github.get(), tag, pins, prior=assets, draft_id=release['id'])
    value = {'schema': 1, 'tag': tag, 'commit': commit, 'manifest_sha256': hashlib.sha256(raw).hexdigest(),
             'draft_id': release['id'], 'assets': assets, 'closure_checks': checks}
    with output.open('xb') as stream:
        stream.write(canonical(value))


def sign_file(path, destination, key_path, password, tag):
    subprocess.run(['minisign', '-Sm', str(path), '-s', str(key_path), '-x', str(destination),
                    '-c', f'gigastt release {path.name}', '-t', f'gigastt {path.name} {tag}'],
                   input=(password + '\n').encode(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   env=subprocess_env(), check=True, timeout=120)
    with regular_reader(path) as source:
        verify_signature(source, destination, PUBLIC_KEY)


def verify_application_signatures(dist, assets):
    binaries = {name: pin for name, pin in assets.items() if name.endswith(('.tar.gz', '.deb'))}
    expected = {f'{pin["sha256"]}  {name}' for name, pin in binaries.items()}
    sums = read_metadata(dist / 'SHA256SUMS.txt').decode('ascii').splitlines()
    require(len(sums) == len(expected) and set(sums) == expected, 'Application checksum inventory mismatch')
    for name, pin in binaries.items():
        require(read_metadata(dist / (name + '.sha256')).decode('ascii').splitlines()
                == [f'{pin["sha256"]}  {name}'], 'Application per-asset checksum mismatch')
    for name in sorted(assets):
        if name.endswith('.minisig'):
            with regular_reader(dist / name.removesuffix('.minisig')) as source:
                verify_signature(source, dist / name, PUBLIC_KEY)


def publish_stage(github, tag, commit, expected_manifest, receipt_path, dist):
    key = require_signing_key(os.environ)
    password = os.environ.get('MINISIGN_PASSWORD', '')
    # The signing secret stays in this process and the private temporary key file,
    # not the environment of any network or verification subprocess.
    os.environ.pop('MINISIGN_SECRET_KEY', None)
    os.environ.pop('MINISIGN_PASSWORD', None)
    manifest, raw, benchmark_raw, pins = read_release(tag)
    verify_source(commit, expected_manifest, raw)
    receipt = strict_json(read_metadata(receipt_path))
    exact_fields(receipt, ('schema', 'tag', 'commit', 'manifest_sha256', 'draft_id', 'assets', 'closure_checks'),
                 'verified draft receipt')
    require(receipt['schema'] == 1 and receipt['tag'] == tag and receipt['commit'] == commit
            and receipt['manifest_sha256'] == hashlib.sha256(raw).hexdigest()
            and receipt['closure_checks'] == {b['id']: 'exact trusted installer closure verified' for b in manifest['bundles']},
            'Draft verification receipt does not bind source/closure')
    github.remote_tag(commit)
    release, objects = github.get()
    prior = check_draft(release, objects, tag, pins, prior=receipt['assets'], draft_id=receipt['draft_id'])
    require(prior == receipt['assets'], 'Verified draft asset inventory differs')
    applications = local_application_assets(dist, tag)
    verify_application_signatures(dist, applications)
    with tempfile.TemporaryDirectory(prefix='gigastt-v4-sign-') as work:
        work = Path(work);generated = work / 'generated';generated.mkdir()
        key_path = work / 'key'
        fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, 'w') as stream:
            stream.write(key + '\n')
        # Sign every exact pre-staged archive/index; all signatures are generated
        # and independently checked before the first upload.
        for name, pin in sorted(prior.items()):
            p = work / name
            github.download(pin, p)
            sign_file(p, generated / (name + '.minisig'), key_path, password, tag)
            p.unlink()
        (generated / MODEL_CATALOGUE_ASSET).write_bytes(raw)
        (generated / BENCHMARK_ASSET).write_bytes(benchmark_raw)
        sums = [f'{pin["sha256"]}  {name}\n' for name, pin in sorted(pins.items())]
        for name in (MODEL_CATALOGUE_ASSET, BENCHMARK_ASSET):
            sums.append(f'{digest(generated / name)}  {name}\n')
        (generated / MODEL_SUMS).write_text(''.join(sums), encoding='ascii')
        for name in (MODEL_CATALOGUE_ASSET, BENCHMARK_ASSET, MODEL_SUMS):
            sign_file(generated / name, generated / (name + '.minisig'), key_path, password, tag)
        key_path.unlink()
        additional = {p.name: file_pin(p) for p in generated.iterdir()}
        expected_model_additions = {name + '.minisig' for name in pins} | {
            name for base in (MODEL_CATALOGUE_ASSET, BENCHMARK_ASSET, MODEL_SUMS)
            for name in (base, base + '.minisig')}
        require(set(additional) == expected_model_additions and not (set(pins) & set(additional) or set(pins) & set(applications) or set(additional) & set(applications)),
                'Combined asset name collision or incomplete signatures')
        current = dict(pins);verified = dict(prior)
        # Recheck exact draft identity before every no-clobber upload, then
        # include the returned new asset ID in all subsequent checks.
        for folder, files in ((generated, additional), (dist, applications)):
            for name, pin in sorted(files.items()):
                check_draft(*github.get(), tag, current, prior=verified, draft_id=release['id'])
                asset_id = github.upload(release['id'], folder / name, pin)
                current[name] = pin;verified[name] = {'id': asset_id, **pin}
                check_draft(*github.get(), tag, current, prior=verified, draft_id=release['id'])
        github.remote_tag(commit)
        check_draft(*github.get(), tag, current, prior=verified, draft_id=release['id'])
        github.publish(release['id'], '-' in tag)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for mode in ('verify', 'publish'):
        command = sub.add_parser(mode)
        command.add_argument('--tag', required=True)
        command.add_argument('--commit', required=True)
        command.add_argument('--manifest-sha256', required=True)
        command.add_argument('--receipt', type=Path, required=True)
        if mode == 'publish':
            command.add_argument('--dist', type=Path, required=True)
    args = parser.parse_args()
    require(bool(re.fullmatch('[0-9a-f]{40}', args.commit)), 'Invalid pinned release commit')
    github = GithubDraft(gh_repository(), args.tag)
    if args.command == 'verify':
        verify_stage(github, args.tag, args.commit, args.manifest_sha256, args.receipt)
    else:
        publish_stage(github, args.tag, args.commit, args.manifest_sha256, args.receipt, args.dist)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError) as error:
        sys.exit(f'Combined release validation failed: {error}')
