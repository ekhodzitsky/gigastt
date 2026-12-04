#!/usr/bin/env python3
"""Deliver exactly qualified supplemental GigaAM FP32 CPU packs in bounded volumes."""
import argparse
from dataclasses import dataclass
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import stat
import tempfile
import time
import tomllib
import urllib.parse
import urllib.request

from package_v4_rnnt import (
    CHUNK, DOWNLOAD_DEADLINE_SECONDS, MAX_ARCHIVE_BYTES, HTTPSRedirects,
    Payload, SingleGzip, archive_digest, end_padding, expected_digest, header,
    padding, payload, prepared_destination, regular_reader, require_bytes,
    require_https, transfer, verify_signature,
)

CATALOGUE_ROOT = Path(__file__).resolve().with_name('gigaam-v4-supplemental-fp32-v1')
RAW_VOLUME_CAP = 1_700_000_000
METADATA_RESERVE = 1_048_576
INDEX_CAP = 64 * 1024
SAFE_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,254}\Z')
SAFE_ID = re.compile(r'[a-z0-9][a-z0-9-]{0,79}\Z')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical_json(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')) + '\n').encode('utf-8')


def strict_name(name):
    if not isinstance(name, str) or not SAFE_NAME.fullmatch(name):
        raise ValueError(f'Invalid trusted payload basename: {name!r}')
    return name


def strict_destination(name):
    parts = name.split('/')
    if len(parts) != 2 or parts[0] not in {'file', 'native', 'sidecar'}:
        raise ValueError(f'Invalid trusted payload destination: {name!r}')
    strict_name(parts[1])
    return name


def checked_digest(value):
    if not isinstance(value, str):
        raise ValueError('Expected a SHA-256 string')
    return expected_digest(value)


def pinned(data):
    if set(data) != {'bytes', 'sha256'} or type(data['bytes']) is not int or not 0 < data['bytes'] <= RAW_VOLUME_CAP:
        raise ValueError('Invalid trusted payload size/digest')
    return Payload(data['bytes'], checked_digest(data['sha256']))


@dataclass(frozen=True)
class Member:
    destination: str
    payload: Payload


@dataclass(frozen=True)
class Volume:
    name: str
    members: dict


@dataclass(frozen=True)
class Plan:
    bundle: str
    runtime: dict
    volumes: tuple
    trusted_plan_sha256: str


def tar_cost(size):
    return 512 + size + padding(size)


def make_plan(bundle, runtime, provenance, license_bytes, *, raw_cap=RAW_VOLUME_CAP-METADATA_RESERVE):
    if not SAFE_ID.fullmatch(bundle) or not runtime or not 0 < raw_cap <= RAW_VOLUME_CAP-METADATA_RESERVE:
        raise ValueError('Invalid supplemental bundle or raw volume limit')
    for name, entry in runtime.items():
        strict_destination(name)
        if not isinstance(entry, Payload) or type(entry.size) is not int or not 0 < entry.size <= raw_cap:
            raise ValueError('Invalid pinned runtime payload')
        checked_digest(entry.sha256)
        if entry.data is not None:
            raise ValueError('Runtime payload must be read from the exact local export')
    buckets = []
    members = {}
    total = 0
    for i, (name, entry) in enumerate(sorted(runtime.items())):
        cost = tar_cost(entry.size)
        if cost > raw_cap:
            raise ValueError('A single member exceeds the raw volume limit')
        if total + cost > raw_cap:
            buckets.append(members)
            members, total = {}, 0
        members[f'payload/{i:06d}.bin'] = Member(name, entry)
        total += cost
    buckets.append(members)
    if len(buckets) > 99:
        raise ValueError('Too many volumes')
    common = {'LICENSE-GigaAM': payload(license_bytes), 'PROVENANCE.json': payload(provenance)}
    checksum_entries = {**runtime, **common}
    common['SHA256SUMS'] = payload(''.join(f'{v.sha256}  {k}\n' for k, v in sorted(checksum_entries.items())).encode('ascii'))
    volumes = []
    for i, bucket in enumerate(buckets, 1):
        name = f'{bundle}-part{i:02d}-of{len(buckets):02d}.tar.gz'
        volume_manifest = canonical_json({'schema': 1, 'bundle': bundle, 'part': i, 'parts': len(buckets),
                                          'members': {alias: {'destination': m.destination, 'bytes': m.payload.size, 'sha256': m.payload.sha256}
                                                      for alias, m in sorted(bucket.items())}})
        metadata = {'VOLUME.json': Member(f'metadata/volume-{i:02d}.json', payload(volume_manifest))}
        if i == 1:
            metadata.update({key: Member(key, value) for key, value in common.items()})
        metadata_bytes = sum(tar_cost(m.payload.size) for m in metadata.values())
        if metadata_bytes + 10_240 > METADATA_RESERVE:
            raise ValueError('Volume metadata exceeds the fixed reserve')
        entries = {**bucket, **metadata}
        tar_bytes = sum(tar_cost(m.payload.size) for m in entries.values())
        if tar_bytes + end_padding(tar_bytes) > RAW_VOLUME_CAP:
            raise ValueError('Raw volume exceeds its fixed cap')
        volumes.append(Volume(name, entries))
    trusted = canonical_json({'bundle': bundle, 'volumes': [{'name': v.name, 'members': {k: {'destination': m.destination, 'bytes': m.payload.size, 'sha256': m.payload.sha256} for k, m in sorted(v.members.items())}} for v in volumes]})
    return Plan(bundle, dict(runtime), tuple(volumes), digest(trusted))


def read_small(path, cap):
    with regular_reader(path) as stream:
        data = stream.read(cap + 1)
    if len(data) > cap:
        raise ValueError(f'Metadata exceeds size cap: {path}')
    return data


def read_pinned_metadata(root, row, cap):
    if set(row) != {'file', 'bytes', 'sha256'}:
        raise ValueError('Invalid trusted metadata pin')
    name = strict_name(row['file'])
    entry = pinned({k: row[k] for k in ('bytes', 'sha256')})
    data = read_small(root / name, cap)
    if len(data) != entry.size or digest(data) != entry.sha256:
        raise ValueError(f'Pinned metadata digest mismatch: {name}')
    return data, entry


def put_unique(runtime, name, entry):
    if name in runtime:
        raise ValueError(f'Duplicate trusted destination: {name}')
    runtime[name] = entry


def catalogue_plan(bundle, root=CATALOGUE_ROOT):
    root = Path(root)
    catalog = json.loads(read_small(root / 'catalogue.json', INDEX_CAP))
    if catalog['schema'] != 1 or bundle not in catalog['bundles']:
        raise ValueError('Unknown supplemental FP32 bundle')
    notice = catalog['license']
    license_bytes, _ = read_pinned_metadata(root.parent / 'licences', notice, INDEX_CAP)
    config = catalog['bundles'][bundle]
    runtime = {}
    for mode, row in config.get('profiles', {}).items():
        descriptor, entry = read_pinned_metadata(root, row['descriptor'], INDEX_CAP)
        d = tomllib.loads(descriptor.decode('utf-8'))
        if (mode, d['mode']) not in {('file', 'full_context'), ('native', 'streaming')} or d['family'] != config['family'] or d['head'] != config['head'] or d['precision'] != 'fp32' or d['provider'] != 'cpu':
            raise ValueError('Trusted profile descriptor does not match bundle')
        if d['provenance'] != config['provenance'] or d['styles'] != ['raw', 'e2e']:
            raise ValueError('Trusted profile provenance/style mismatch')
        put_unique(runtime, f'{mode}/manifest.toml', entry)
        for art in d['artifacts'].values():
            name = strict_name(art['file'])
            put_unique(runtime, f'{mode}/{name}', pinned({k: art[k] for k in ('bytes', 'sha256')}))
        if index := d.get('encoder_external_index'):
            local = row['external_index']
            raw, pin = read_pinned_metadata(root, local, 256 * 1024)
            if index['bytes'] != pin.size or index['sha256'] != pin.sha256:
                raise ValueError('Trusted external index differs from runtime manifest')
            put_unique(runtime, f'{mode}/{strict_name(index["file"])}', pin)
            external = json.loads(raw)
            if len(external) != row['external_count'] or sum(v['bytes'] for v in external.values()) != row['external_bytes']:
                raise ValueError('Trusted external inventory count/size mismatch')
            for name, value in external.items():
                put_unique(runtime, f'{mode}/{strict_name(name)}', pinned(value))
        elif row.keys() != {'descriptor'}:
            raise ValueError('Unexpected external inventory for inlined profile')
    if sidecar := config.get('sidecar'):
        if runtime:
            raise ValueError('Sidecar cannot masquerade as a file or native pack')
        put_unique(runtime, f'sidecar/{strict_name(sidecar["file"])}', pinned({k: sidecar[k] for k in ('bytes', 'sha256')}))
    if len(runtime) != config['runtime_files'] or sum(v.size for v in runtime.values()) != config['runtime_bytes']:
        raise ValueError('Trusted runtime inventory count/size mismatch')
    provenance = canonical_json({'catalogue_schema': 1, 'bundle': bundle, 'qualified_runtime': catalog['qualified_runtime'], 'profile': config, 'license': notice})
    plan = make_plan(bundle, runtime, provenance, license_bytes)
    if len(plan.volumes) != config['volumes']:
        raise ValueError('Unexpected deterministic volume count')
    return plan


class HashWriter:
    """Bound compressed bytes during both a real write and a hash-only replay."""
    def __init__(self, output=None):
        self.output = output
        self.size = 0
        self.hash = hashlib.sha256()

    def write(self, data):
        self.size += len(data)
        if self.size > MAX_ARCHIVE_BYTES:
            raise ValueError('Archive exceeds compressed size limit')
        if self.output is not None and self.output.write(data) != len(data):
            raise OSError('Short archive write')
        self.hash.update(data)
        return len(data)

    def flush(self):
        if self.output is not None:
            self.output.flush()

    def result(self, name):
        return {'name': name, 'bytes': self.size, 'sha256': self.hash.hexdigest()}


def write_volume(volume, sources, output=None):
    sink = HashWriter(output)
    total = 0
    with gzip.GzipFile(filename='', fileobj=sink, mode='wb', mtime=0, compresslevel=1) as tar:
        for name, member in sorted(volume.members.items()):
            entry = member.payload
            record = header(name, entry.size)
            tar.write(record)
            if entry.data is None:
                with regular_reader(sources[member.destination]) as source:
                    if os.fstat(source.fileno()).st_size != entry.size:
                        raise ValueError(f'Wrong size for pinned export: {member.destination}')
                    transfer(source, tar, entry, member.destination)
                    if source.read(1):
                        raise ValueError(f'Unexpected extra export bytes: {member.destination}')
            else:
                transfer(io.BytesIO(entry.data), tar, entry, name)
            pad = padding(entry.size)
            tar.write(bytes(pad))
            total += len(record) + entry.size + pad
        tar.write(bytes(end_padding(total)))
    sink.flush()
    return sink.result(volume.name)


def validate_sources(plan, sources):
    if sources.keys() != plan.runtime.keys():
        raise ValueError('Supply every exact runtime source, and no other source')


def encode_index(plan, rows):
    return canonical_json({'schema': 1, 'bundle': plan.bundle, 'trusted_plan_sha256': plan.trusted_plan_sha256, 'volumes': rows})


def build_bundle(plan, sources, output_dir):
    validate_sources(plan, sources)
    with prepared_destination(output_dir) as staging:
        rows = []
        for volume in plan.volumes:
            with (staging / volume.name).open('xb') as stream:
                rows.append(write_volume(volume, sources, stream))
                stream.flush()
                os.fsync(stream.fileno())
        index = encode_index(plan, rows)
        with (staging / 'index.json').open('xb') as stream:
            stream.write(index)
            stream.flush()
            os.fsync(stream.fileno())
        with (staging / 'index.sha256').open('x', encoding='ascii') as stream:
            stream.write(f'{digest(index)}  index.json\n')
            stream.flush()
            os.fsync(stream.fileno())
    return Path(output_dir) / 'index.json'


def read_index(plan, path, expected, *, signature=None, public_key=None):
    if (signature is None) != (public_key is None):
        raise ValueError('Both signature and trusted public key are required for verification')
    with regular_reader(path) as stream:
        raw = stream.read(INDEX_CAP + 1)
        if len(raw) > INDEX_CAP or digest(raw) != checked_digest(expected):
            raise ValueError('Bundle index size or SHA-256 mismatch')
        if signature is not None:
            stream.seek(0)
            verify_signature(stream, signature, public_key)
            stream.seek(0)
            if stream.read(INDEX_CAP + 1) != raw:
                raise ValueError('Index changed during signature verification')
    index = json.loads(raw)
    if not isinstance(index, dict) or set(index) != {'schema', 'bundle', 'trusted_plan_sha256', 'volumes'} or type(index['schema']) is not int or index['schema'] != 1 or index['bundle'] != plan.bundle or index['trusted_plan_sha256'] != plan.trusted_plan_sha256 or not isinstance(index['volumes'], list) or len(index['volumes']) != len(plan.volumes):
        raise ValueError('Unexpected bundle index schema, identity or volume count')
    for row, volume in zip(index['volumes'], plan.volumes):
        if not isinstance(row, dict) or set(row) != {'name', 'bytes', 'sha256'} or row['name'] != volume.name or type(row['bytes']) is not int or not 0 < row['bytes'] <= MAX_ARCHIVE_BYTES or checked_digest(row['sha256']) != row['sha256']:
            raise ValueError('Invalid or reordered volume index row')
    if canonical_json(index) != raw:
        raise ValueError('Bundle index is not canonical')
    return index


def reproduce_bundle(plan, sources, index_path, expected):
    validate_sources(plan, sources)
    index = read_index(plan, index_path, expected)
    rows = [write_volume(v, sources) for v in plan.volumes]
    if rows != index['volumes']:
        raise ValueError('Hash-only rebuild differs from original canonical archive bytes')
    return index


def unpack_volume(stream, staging, volume):
    tar = SingleGzip(stream)
    total = 0
    for name, member in sorted(volume.members.items()):
        entry = member.payload
        record = header(name, entry.size)
        require_bytes(tar, record, f'header for {name}')
        destination = staging / member.destination
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open('xb') as out:
            transfer(tar, out, entry, member.destination)
            out.flush()
            os.fsync(out.fileno())
        destination.chmod(0o644)
        pad = padding(entry.size)
        require_bytes(tar, bytes(pad), 'member padding')
        total += len(record) + entry.size + pad
    require_bytes(tar, bytes(end_padding(total)), 'end padding')
    if tar.read(1):
        raise ValueError('Unexpected trailing archive payload')
    return tar.compressed_digest.hexdigest()


def verify_installed(plan, directory):
    expected = {m.destination: m.payload for v in plan.volumes for m in v.members.values()}
    directory = Path(directory)
    actual = set()
    expected_dirs = {str(parent) for name in expected for parent in Path(name).parents if parent != Path('.')}
    for path in directory.rglob('*'):
        name = str(path.relative_to(directory))
        mode = path.lstat().st_mode
        if stat.S_ISREG(mode):
            actual.add(name)
        elif not stat.S_ISDIR(mode) or name not in expected_dirs:
            raise ValueError(f'Unexpected non-regular installed entry: {name}')
    if set(expected) != actual:
        raise ValueError('Installed regular-file closure mismatch')
    for name, entry in expected.items():
        with regular_reader(directory / name) as stream:
            if os.fstat(stream.fileno()).st_size != entry.size or hashlib.file_digest(stream, 'sha256').hexdigest() != entry.sha256:
                raise ValueError(f'Installed payload mismatch: {name}')
    return {'files': len(expected), 'bytes': sum(x.size for x in expected.values())}


def install_bundle(plan, index_path, expected, destination, *, signature=None, public_key=None):
    index_path = Path(index_path)
    index = read_index(plan, index_path, expected, signature=signature, public_key=public_key)
    expected_names = {v.name for v in plan.volumes}
    actual = {p.name for p in index_path.parent.glob(f'{plan.bundle}-part*.tar.gz')}
    if actual != expected_names:
        raise ValueError('Missing, extra or mixed-profile volume names')
    with prepared_destination(destination) as staging:
        for row, volume in zip(index['volumes'], plan.volumes):
            with regular_reader(index_path.parent / volume.name) as stream:
                if os.fstat(stream.fileno()).st_size != row['bytes'] or archive_digest(stream) != row['sha256']:
                    raise ValueError(f'Volume size or SHA-256 mismatch: {volume.name}')
                if unpack_volume(stream, staging, volume) != row['sha256']:
                    raise ValueError('Volume changed during extraction')
        verify_installed(plan, staging)
    return Path(destination)


def download_bounded(url, output, cap):
    deadline = time.monotonic() + DOWNLOAD_DEADLINE_SECONDS
    opener = urllib.request.build_opener(HTTPSRedirects())
    with opener.open(require_https(url), timeout=30) as response, Path(output).open('xb') as stream:
        size = 0
        while part := response.read1(CHUNK):
            size += len(part)
            if size > cap:
                raise ValueError('Download exceeds pinned size limit')
            if time.monotonic() > deadline:
                raise TimeoutError('Download deadline exceeded')
            stream.write(part)
    return Path(output)


def download_bundle(plan, url, expected, destination, *, signature=None, public_key=None):
    destination = Path(destination)
    if os.path.lexists(destination):
        raise FileExistsError(f'Destination already exists: {destination}')
    require_https(url)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='gigastt-v4-profile-download-', dir=destination.parent) as work:
        work = Path(work)
        index_path = download_bounded(url, work / 'index.json', INDEX_CAP)
        index = read_index(plan, index_path, expected, signature=signature, public_key=public_key)
        for row in index['volumes']:
            download_bounded(urllib.parse.urljoin(url, row['name']), work / row['name'], row['bytes'])
        return install_bundle(plan, index_path, expected, destination, signature=signature, public_key=public_key)


def source_paths(plan, args):
    roots = {'file': args.file_dir, 'native': args.native_dir, 'sidecar': args.sidecar_dir}
    needed = {name.split('/', 1)[0] for name in plan.runtime}
    if {k for k, v in roots.items() if v is not None} != needed:
        raise ValueError('Specify exactly the selected bundle source directories')
    return {name: roots[name.split('/', 1)[0]] / name.split('/', 1)[1] for name in plan.runtime}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline', action='store_true', help='Forbid HTTPS download; all other commands are already local')
    parser.add_argument('--bundle', required=True, help='Exact versioned ID from the supplemental catalogue')
    commands = parser.add_subparsers(dest='command', required=True)
    build = commands.add_parser('build', help='Package exact qualified local export bytes')
    reproduce = commands.add_parser('reproduce', help='Hash-only deterministic second build (no duplicate archives)')
    install = commands.add_parser('install', help='Verify and atomically install all local volumes')
    download = commands.add_parser('download', help='Explicit HTTPS index and same-location named volumes; no fallback')
    for command in (build, reproduce):
        command.add_argument('--file-dir', type=Path)
        command.add_argument('--native-dir', type=Path)
        command.add_argument('--sidecar-dir', type=Path)
    build.add_argument('--output-dir', type=Path, required=True)
    for command in (reproduce, install):
        command.add_argument('--index', type=Path, required=True)
    download.add_argument('--url', required=True, help='Explicit HTTPS URL of the trusted volume index')
    for command in (reproduce, install, download):
        command.add_argument('--index-sha256', type=expected_digest, required=True)
    for command in (install, download):
        command.add_argument('--destination', type=Path, required=True)
        command.add_argument('--signature', type=Path, help='Local minisign signature of the index')
        command.add_argument('--public-key', type=Path, help='Trusted minisign public key; required together with signature')
    args = parser.parse_args(argv)
    if args.command == 'download' and (args.offline or os.environ.get('GIGASTT_OFFLINE', '').casefold() in ('1', 'true', 'yes', 'on')):
        parser.error('Offline mode forbids download; use install --index')
    if args.command in ('install', 'download') and (args.signature is None) != (args.public_key is None):
        parser.error('--signature and --public-key must be specified together')
    if args.command in ('install', 'download') and args.signature is not None and shutil.which('minisign') is None:
        parser.error('Signed pack installation requires minisign on PATH')
    try:
        plan = catalogue_plan(args.bundle)
        if args.command == 'build':
            result = build_bundle(plan, source_paths(plan, args), args.output_dir)
        elif args.command == 'reproduce':
            result = reproduce_bundle(plan, source_paths(plan, args), args.index, args.index_sha256)
        else:
            verification = {'signature': args.signature, 'public_key': args.public_key}
            if args.command == 'install':
                result = install_bundle(plan, args.index, args.index_sha256, args.destination, **verification)
            else:
                result = download_bundle(plan, args.url, args.index_sha256, args.destination, **verification)
        print(result)
    except (OSError, ValueError, EOFError, subprocess.SubprocessError) as error:
        parser.exit(1, f'{parser.prog}: {error}\n')


if __name__ == '__main__':
    main()
