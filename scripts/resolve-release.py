#!/usr/bin/env python3
"""Resolve and validate release source without creating tags or publishing."""
import hashlib
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path


def git(*args):
    return subprocess.check_output(['git', *args], text=True).strip()


def resolve(tag):
    # Docker tags cannot contain SemVer build metadata (+suffix).
    number = r'(?:0|[1-9][0-9]*)'
    if not re.fullmatch(rf'v{number}\.{number}\.{number}(?:-[0-9A-Za-z.-]+)?', tag):
        raise ValueError('expected vMAJOR.MINOR.PATCH with optional prerelease suffix')
    if '-' in tag:
        for part in tag.split('-', 1)[1].split('.'):
            if not part or (part.isdigit() and len(part) > 1 and part[0] == '0'):
                raise ValueError('invalid SemVer prerelease identifier')
    if len(tag[1:] + '-cuda') > 128:
        raise ValueError('release version exceeds Docker tag length')
    git('fetch', '--no-tags', '--depth=1', 'origin', f'refs/tags/{tag}')
    commit = git('rev-parse', '--verify', 'FETCH_HEAD^{commit}')
    version = workspace_version(commit)
    if version != tag[1:]:
        raise ValueError(f'tag {tag} disagrees with workspace version {version}')
    return {'tag': tag, 'commit': commit, 'version': version}


FIRST_COMBINED_TAG = 'v2.23.0'


def combined_source(commit, tag, requested):
    """Scope the first combined release separately from later app-only patches."""
    marker = 'scripts/release_v4_models.py'
    manifest = 'models/v4-release-manifest.json'
    report = 'models/v4-release-benchmark.json'
    present = lambda path: git('ls-tree', '--name-only', commit, path) == path
    v4_enabled = present(marker)
    if not v4_enabled:
        if requested or tag == FIRST_COMBINED_TAG or present(manifest) or present(report):
            raise ValueError('combined v4 release requested or required for unsupported tagged source')
        return {'combined_v4': 'false', 'v4_enabled': 'false', 'manifest_sha256': ''}
    server = tomllib.loads(git('show', f'{commit}:crates/gigastt/Cargo.toml'))
    if 'v4-mkl' not in server.get('features', {}):
        raise ValueError('v4-aware tagged server has no qualified optional v4 build feature')
    if not requested:
        if tag == FIRST_COMBINED_TAG:
            raise ValueError('first v4 release requires explicit combined_v4 authorization')
        # Ordinary later application releases retain optional v4 support but
        # can reference the prior immutable model release; no forced repack.
        return {'combined_v4': 'false', 'v4_enabled': 'true', 'manifest_sha256': ''}
    if not present(manifest) or not present(report):
        raise ValueError('combined v4 release requires final model catalogue and completed benchmark receipt')
    from release_v4_models import strict_json, validate_benchmark, exact_fields, RNNT, SUPPLEMENTAL
    raw = subprocess.check_output(['git', 'show', f'{commit}:{manifest}'])
    benchmark = subprocess.check_output(['git', 'show', f'{commit}:{report}'])
    if len(raw) > 1024 * 1024 or len(benchmark) > 1024 * 1024:
        raise ValueError('oversized combined release metadata')
    config = strict_json(raw)
    exact_fields(config, ('schema', 'application_tag', 'benchmark', 'bundles'), 'combined release')
    if type(config['schema']) is not int or config['schema'] != 1 or config['application_tag'] != tag:
        raise ValueError('combined v4 catalogue is not scoped to this release tag')
    if (not isinstance(config['bundles'], list) or len(config['bundles']) != 5
            or [item.get('id') for item in config['bundles'] if isinstance(item, dict)] != [RNNT, *SUPPLEMENTAL]):
        raise ValueError('combined v4 catalogue omits a qualified bundle')
    validate_benchmark(benchmark, config)
    return {'combined_v4': 'true', 'v4_enabled': 'true', 'manifest_sha256': hashlib.sha256(raw).hexdigest()}


def workspace_version(commit):
    """Check that all built workspace crates share the source version."""
    manifest = tomllib.loads(git('show', f'{commit}:Cargo.toml'))
    version = manifest['workspace']['package']['version']
    for member in manifest['workspace']['members']:
        package = tomllib.loads(git('show', f'{commit}:{member}/Cargo.toml'))['package']
        effective = package['version']
        if effective == {'workspace': True}:
            effective = version
        if effective != version:
            raise ValueError(f'{member} version {effective} disagrees with {version}')
    return version


def provenance(source, env):
    """SLSA v1 workflow build type, including the manual source selection.

    The default action predicate records only the invocation commit. Keep that
    dependency and add the exact source consumed by every artifact producer.
    """
    repository = env['GITHUB_SERVER_URL'] + '/' + env['GITHUB_REPOSITORY']
    workflow_path = env['GITHUB_WORKFLOW_REF'].removesuffix('@' + env['GITHUB_REF']).removeprefix(env['GITHUB_REPOSITORY'] + '/')
    external = {'workflow': {
        'ref': env['GITHUB_REF'], 'repository': repository, 'path': workflow_path,
    }}
    if env['GITHUB_EVENT_NAME'] == 'workflow_dispatch':
        external['inputs'] = {'tag': source['tag']}
        if source.get('combined_v4') == 'true':
            external['inputs']['combined_v4'] = True
    return {
        'buildDefinition': {
            'buildType': 'https://actions.github.io/buildtypes/workflow/v1',
            'externalParameters': external,
            # Preserve the GitHub context carried by the standard provenance
            # generator; the attestations API validates these fields too.
            'internalParameters': {'github': {
                'event_name': env['GITHUB_EVENT_NAME'],
                'repository_id': env['GITHUB_REPOSITORY_ID'],
                'repository_owner_id': env['GITHUB_REPOSITORY_OWNER_ID'],
                'runner_environment': env['RUNNER_ENVIRONMENT'],
            }},
            'resolvedDependencies': [
                {'uri': 'git+' + repository + '@' + env['GITHUB_REF'],
                 'digest': {'gitCommit': env['GITHUB_SHA']}},
                {'uri': 'git+' + repository + '@refs/tags/' + source['tag'],
                 'digest': {'gitCommit': source['commit']}},
            ],
        },
        'runDetails': {
            'builder': {'id': env['GITHUB_SERVER_URL'] + '/' + env['GITHUB_WORKFLOW_REF']},
            'metadata': {'invocationId': repository + '/actions/runs/' + env['GITHUB_RUN_ID']
                         + '/attempts/' + env['GITHUB_RUN_ATTEMPT']},
        },
    }


def main():
    requested = os.environ.get('COMBINED_V4', 'false').lower()
    if requested not in ('true', 'false'):
        raise ValueError('invalid combined_v4 authorization value')
    if requested == 'true' and os.environ['GITHUB_EVENT_NAME'] != 'workflow_dispatch':
        raise ValueError('combined v4 publication requires manual dispatch')
    result = resolve(os.environ['RELEASE_TAG'])
    result.update(combined_source(result['commit'], result['tag'], requested == 'true'))
    result['prerelease'] = 'true' if '-' in result['version'] else 'false'
    result['predicate'] = json.dumps(provenance(result, os.environ), separators=(',', ':'))
    metadata = {
        'schema': 1, 'tag': result['tag'], 'commit': result['commit'],
        'repository': os.environ['GITHUB_REPOSITORY'],
        'run_id': int(os.environ['GITHUB_RUN_ID']),
        'run_attempt': int(os.environ['GITHUB_RUN_ATTEMPT']),
    }
    if result['v4_enabled'] == 'true':
        metadata['v4_enabled'] = True
    if result['combined_v4'] == 'true':
        metadata.update(combined_v4=True, v4_manifest_sha256=result['manifest_sha256'])
    Path(os.environ['RELEASE_METADATA_PATH']).write_text(json.dumps(metadata) + '\n')
    # Publish outputs only after every validation succeeds.
    with Path(os.environ['GITHUB_OUTPUT']).open('a') as output:
        for key, value in result.items():
            output.write(f'{key}={value}\n')
    print(json.dumps(result))


if __name__ == '__main__':
    try:
        main()
    except (KeyError, ValueError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(f'release source validation failed: {error}')
