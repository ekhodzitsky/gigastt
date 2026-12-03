#!/usr/bin/env python3
"""Identify and provision the pinned built-in RNNT recognition smoke models."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

from pinned_asr_models import ASSETS_FILE, require_no_manifest, verify_model_file


ROOT = Path(__file__).resolve().parents[1]


def rnnt_pins():
    pins = json.loads(ASSETS_FILE.read_text())['models']['rnnt']
    if not isinstance(pins, dict) or len(pins) != 4:
        raise ValueError('expected exactly four pinned RNNT models')
    for name, checksum in pins.items():
        if (not name or name in ('.', '..') or Path(name).name != name
                or not isinstance(checksum, str) or not re.fullmatch(r'[0-9a-f]{64}', checksum)):
            raise ValueError('invalid built-in RNNT model pin')
    return pins


def verify_models(directory, pins):
    for name, checksum in pins.items():
        verify_model_file(directory / name, checksum, f'rnnt/{name}')


def provision(directory, pins):
    directory = directory.resolve()
    try:
        require_no_manifest(directory, 'rnnt')
        verify_models(directory, pins)
    except (OSError, ValueError) as error:
        print(f'Recognition model cache needs provisioning: {error}', flush=True)
        subprocess.run(['cargo', 'run', '-p', 'gigastt', '--', 'download',
                        '--model-variant', 'rnnt', '--model-dir', str(directory),
                        '--skip-diarization'], cwd=ROOT, check=True)
        verify_models(directory, pins)
    else:
        print('Verified the pinned RNNT cache; downloader skipped.')

    for name, checksum in pins.items():
        print(f'{checksum}  {directory / name}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--cache-key', action='store_true', help='print the GitHub Actions cache key output')
    mode.add_argument('--provision', type=Path, help='verify or download the pinned RNNT files')
    args = parser.parse_args()
    pins = rnnt_pins()
    if args.cache_key:
        encoded = json.dumps(pins, sort_keys=True, separators=(',', ':')).encode()
        print(f'cache_key=gigastt-rnnt-smoke-{hashlib.sha256(encoded).hexdigest()}')
    else:
        provision(args.provision, pins)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        sys.exit(f'RNNT model provisioning failed: {error}')
