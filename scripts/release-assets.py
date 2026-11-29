#!/usr/bin/env python3
"""List required release assets, adding signatures only when signing is enabled."""
import argparse
from pathlib import Path
import sys
import stat
import tempfile


def assets(directory, signed):
    files = []
    for pattern in ('*.tar.gz', '*.sha256', '*.deb', 'SHA256SUMS.txt', '*.cdx.json'):
        matches = sorted(path for path in directory.glob(pattern) if path.is_file())
        if not matches:
            raise ValueError(f'missing required release artifact: {pattern}')
        files.extend(matches)
    if signed:
        signatures = [Path(str(path) + '.minisig') for path in files
                      if not path.name.endswith('.sha256')]
        for signature in signatures:
            if not signature.is_file():
                raise ValueError(f'missing required signature: {signature.name}')
        files.extend(signatures)
    return files


def normalize_checksums(directory, tag):
    """Verify the combined release's original sidecars, then canonicalize markers.

    GNU sha256sum on Windows writes the binary marker (" *"), while the
    immutable tagged verifier expects the text marker ("  "). Both identify
    the same binary hash. Never switch archive hashing to text mode or
    regenerate an incorrect sidecar from the payload.
    """
    from release_v4_models import application_asset_names, digest, regular_reader

    if not stat.S_ISDIR(directory.lstat().st_mode):
        raise ValueError('application directory must be a real directory')
    binaries = {name for name in application_asset_names(tag)
                if name.endswith(('.tar.gz', '.deb'))}
    expected = binaries | {name + '.sha256' for name in binaries}
    if {path.name for path in directory.iterdir()} != expected:
        raise ValueError('incomplete or extra application archive/checksum set')
    replacements = {}
    for name in sorted(binaries):
        raw_digest = digest(directory / name).encode('ascii')
        basename = name.encode('ascii')
        canonical = raw_digest + b'  ' + basename + b'\n'
        sidecar = directory / (name + '.sha256')
        with regular_reader(sidecar) as stream:
            raw = stream.read(len(canonical) + 2)
        valid = {raw_digest + marker + basename + ending
                 for marker in (b'  ', b' *') for ending in (b'\n', b'\r\n')}
        if raw not in valid:
            raise ValueError(f'invalid application checksum: {sidecar.name}')
        if raw != canonical:
            replacements[sidecar] = canonical

    # No validation failure can rewrite a previously validated sidecar.
    # Stage all new bytes before individually replacing the noncanonical files.
    if replacements:
        with tempfile.TemporaryDirectory(dir=directory) as temporary:
            stage = Path(temporary)
            for path, canonical in replacements.items():
                (stage / path.name).write_bytes(canonical)
            for path in replacements:
                (stage / path.name).replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--signed', action='store_true')
    mode.add_argument('--unsigned', action='store_true')
    mode.add_argument('--normalize-checksums', metavar='TAG')
    args = parser.parse_args()
    if args.normalize_checksums is not None:
        normalize_checksums(args.directory, args.normalize_checksums)
    else:
        print('\n'.join(str(path) for path in assets(args.directory, args.signed)))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError) as error:
        sys.exit(f'Release asset validation failed: {error}')
