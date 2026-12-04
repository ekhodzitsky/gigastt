#!/usr/bin/env python3
"""Model-free checks on the exact packaged optional-v4 Linux GNU binary."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

LICENSE = Path(__file__).resolve().parents[1] / 'crates/gigastt-core/src/inference/v4/frontend/gigaam_v4_frontend.LICENSE'
FEATURE_OFF = 'requires a GNU Linux x86-64 build with --features v4-mkl'


def check_binary(binary, version, work):
    home = work / 'home';home.mkdir()
    model = work / 'empty-model';model.mkdir()
    runtime = work / 'empty-runtime';runtime.mkdir()
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('GIGASTT_', 'ORT_', 'MKL_', 'OMP_', 'KMP_', 'LD_', 'OPENBLAS_', 'RUST_LOG', 'XDG_'))}
    env.update(HOME=str(home), XDG_CACHE_HOME=str(home / 'cache'), XDG_CONFIG_HOME=str(home / 'config'),
               GIGASTT_OFFLINE='1', RUST_LOG='error')

    def run(args):
        return subprocess.run([str(binary), *args], cwd=work, env=env, text=True, capture_output=True, timeout=30)

    actual = run(['--version'])
    if actual.returncode or actual.stdout.strip() != 'gigastt ' + version:
        raise ValueError('Packaged application version mismatch')
    # Existing legacy default is still explicitly offline INT8 RNNT. No model
    # files or MKL library are present, and no network or ASR can be attempted.
    old = run(['--offline', 'download', '--model-dir', str(model), '--skip-diarization'])
    legacy_text = old.stdout + old.stderr
    if old.returncode == 0 or 'offline mode' not in legacy_text or 'v3_rnnt_encoder_int8.onnx' not in legacy_text:
        raise ValueError('Packaged default legacy INT8 RNNT selector changed')
    if tuple(int(part) for part in version.split('-', 1)[0].split('.')) >= (2, 24, 0):
        for pack, option in (
            ('gigaam-v4-rnnt-fp32-cpu-v1', '--archive'),
            ('gigaam-v4-ctc-fp32-cpu-v1', '--pack-index'),
        ):
            destination = work / pack
            result = run(['--offline', 'download', '--pack', pack, '--destination', str(destination)])
            if (result.returncode == 0 or f'Offline mode requires {option} FILE' not in result.stderr
                    or os.path.lexists(destination)):
                raise ValueError(f'Packaged {pack} offline installer skipped its local input requirement')
    for family, head in (('gigaam_v4', 'rnnt'), ('gigaam_v4', 'ctc'), ('gigaam_multilingual_v2', 'rnnt')):
        args = ['--offline', 'transcribe', str(work / 'missing.wav'), '--model-dir', str(model),
                '--model-family', family, '--model-head', head, '--model-precision', 'fp32',
                '--transcript-style', 'raw', '--v4-mkl-runtime-dir', str(runtime)]
        result = run(args);text = result.stdout + result.stderr
        if result.returncode == 0 or FEATURE_OFF in text or 'model load error at' not in text:
            raise ValueError('Packaged explicit v4 capability did not reach the local pack loader')
        wrong = list(args);wrong[wrong.index('fp32')] = 'int8'
        result = run(wrong);text = result.stdout + result.stderr
        if result.returncode == 0 or 'fp32' not in text or 'model load error at' in text:
            raise ValueError('Packaged unqualified v4 INT8 selection was not rejected')
    print('Packaged Linux GNU x86-64: v3 default INT8 RNNT and explicit FP32 v4 capabilities verified without models')


def extract_binary(archive, root):
    # Extract only the two exact regular members; never extract arbitrary paths.
    with tarfile.open(archive, 'r:gz') as pack:
        items = {}
        for member in pack.getmembers():
            key = member.name.removeprefix('./')
            if key in ('gigastt', 'LICENSE-GigaAM-frontend'):
                if key in items or not member.isreg():
                    raise ValueError('Duplicate/nonregular required packaged member')
                items[key] = member
        if set(items) != {'gigastt', 'LICENSE-GigaAM-frontend'}:
            raise ValueError('Packaged binary or embedded coefficient MIT notice missing')
        expected = LICENSE.read_bytes()
        notice = pack.extractfile(items['LICENSE-GigaAM-frontend']).read(len(expected) + 1)
        if notice != expected:
            raise ValueError('Packaged coefficient MIT notice differs')
        if not 0 < items['gigastt'].size <= 512 * 1024**2:
            raise ValueError('Invalid packaged binary size')
        target = root / 'gigastt'
        with pack.extractfile(items['gigastt']) as source, target.open('xb') as output:
            shutil.copyfileobj(source, output)
        target.chmod(0o700)
        with target.open('rb') as binary:
            print('Packaged binary SHA-256:', hashlib.file_digest(binary, 'sha256').hexdigest())
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--archive', type=Path);source.add_argument('--binary', type=Path)
    parser.add_argument('--version', required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='gigastt-v4-binary-check-') as work:
        root = Path(work)
        binary = args.binary.resolve() if args.binary else extract_binary(args.archive, root)
        check_binary(binary, args.version, root)


if __name__ == '__main__':
    main()
