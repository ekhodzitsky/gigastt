#!/usr/bin/env python3
"""Parse real Docker dependency-cache workspaces without building an image."""
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import tomllib
import unittest

ROOT = Path(__file__).resolve().parent.parent


def prepare_cache(dockerfile, directory):
    # These Dockerfiles use simple COPY instructions before one dummy build.
    # Execute only its preparation, never apt, cargo build, or cleanup commands.
    for line in (ROOT / dockerfile).read_text().replace('\\\n', '').splitlines():
        if line.startswith('COPY '):
            sources = shlex.split(line)[1:]
            destination = sources.pop()
            if destination.startswith('/') or not destination.endswith(('/', '.')):
                raise ValueError('expected relative dependency-cache COPY directory')
            target = directory / destination
            target.mkdir(parents=True, exist_ok=True)
            for source in sources:
                if source.startswith('--'):
                    raise ValueError('unexpected COPY option before dependency cache')
                original = ROOT / source
                if original.is_dir():
                    shutil.copytree(original, target, dirs_exist_ok=True)
                else:
                    shutil.copy2(original, target)
        elif line.startswith('RUN ') and 'cargo build --release' in line:
            preparation = line[4:].split('cargo build --release', 1)[0].rstrip()
            if not preparation.endswith('&&'):
                raise ValueError('expected preparation before Cargo dependency build')
            subprocess.run(['sh', '-eu', '-c', preparation[:-2]], cwd=directory, check=True)
            return
    raise ValueError('Dockerfile has no dependency-cache build')


def metadata(directory):
    return subprocess.run(['cargo', 'metadata', '--no-deps', '--locked', '--offline',
                           '--format-version', '1'], cwd=directory, text=True, capture_output=True)


def missing_targets(directory, result):
    data = json.loads(result.stdout)
    missing = [target['src_path'] for package in data['packages']
               for target in package['targets'] if not Path(target['src_path']).is_file()]
    # Cargo metadata can silently omit missing explicit targets, while cargo
    # build rejects them. Check declarations independently of that behavior.
    workspace = tomllib.loads((directory / 'Cargo.toml').read_text())
    for patches in workspace.get('patch', {}).values():
        for name, patch in patches.items():
            if 'path' in patch and not (directory / patch['path'] / 'Cargo.toml').is_file():
                missing.append(f"patch {name}: {patch['path']}/Cargo.toml")
    for member in workspace['workspace']['members']:
        crate = directory / member
        manifest = tomllib.loads((crate / 'Cargo.toml').read_text())
        for kind, folder in [('bench', 'benches'), ('test', 'tests'), ('example', 'examples'), ('bin', 'src/bin')]:
            for target in manifest.get(kind, []):
                if 'path' in target:
                    candidates = [crate / target['path']]
                else:
                    candidates = [crate / folder / (target['name'] + '.rs'),
                                  crate / folder / target['name'] / 'main.rs']
                    if kind == 'bin' and target['name'] == manifest['package']['name']:
                        candidates.append(crate / 'src/main.rs')
                if not any(path.is_file() for path in candidates):
                    missing.append(f"{member}: {kind} {target['name']}")
    return missing


class DockerCacheTests(unittest.TestCase):
    def test_cpu_and_cuda_cache_manifests_parse(self):
        for dockerfile in ('Dockerfile', 'Dockerfile.cuda'):
            with self.subTest(dockerfile=dockerfile), tempfile.TemporaryDirectory() as temp:
                directory = Path(temp)
                prepare_cache(dockerfile, directory)
                result = metadata(directory)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(missing_targets(directory, result), [])

    def test_new_explicit_target_without_stub_is_detected(self):
        for dockerfile in ('Dockerfile', 'Dockerfile.cuda'):
            with self.subTest(dockerfile=dockerfile), tempfile.TemporaryDirectory() as temp:
                directory = Path(temp)
                prepare_cache(dockerfile, directory)
                manifest = directory / 'crates/gigastt-core/Cargo.toml'
                with manifest.open('a') as output:
                    output.write('\n[[bench]]\nname="future_cache_probe"\nharness=false\n')
                result = metadata(directory)
                if result.returncode:
                    self.assertIn('future_cache_probe', result.stderr)
                else:
                    self.assertTrue(any('future_cache_probe' in path for path in missing_targets(directory, result)))

    def test_v4_cpu_target_is_explicit_and_offline(self):
        stages = {}
        for line in (ROOT / 'Dockerfile').read_text().replace('\\\n', '').splitlines():
            if line.startswith('FROM '):
                parts = shlex.split(line)
                stage = parts[3] if len(parts) == 4 else 'default'
                stages[stage] = [line]
            elif stages and line and not line.startswith('#'):
                stages[stage].append(line)
        self.assertEqual(list(stages)[-1], 'default')
        self.assertIn('FROM builder AS v4-builder', stages['v4-builder'])
        self.assertTrue(any('dpkg --print-architecture' in line and 'amd64' in line
                            and 'cargo build --release -p gigastt --locked --features v4-mkl' in line
                            for line in stages['v4-builder']))
        runtime = stages['v4-cpu']
        self.assertIn('ENTRYPOINT ["gigastt", "--offline"]', runtime)
        self.assertIn('CMD ["--help"]', runtime)
        self.assertIn('USER gigastt', runtime)
        self.assertTrue(any(line.startswith('COPY --from=v4-builder /build/target/release/gigastt ')
                            for line in runtime))
        self.assertTrue(any('opura-distribution/notices/' in line for line in runtime))
        self.assertTrue(any('gigaam_v4_frontend.LICENSE' in line for line in runtime))
        self.assertFalse(any('model-fetcher' in line or 'gigastt download' in line for line in runtime))
        self.assertFalse(any('model-fetcher' in line or 'gigastt download' in line
                             for line in stages['v4-builder']))
        self.assertIn('COPY --from=model-fetcher --chown=gigastt:gigastt /models/. /home/gigastt/.gigastt/models/',
                      stages['default'])
        self.assertIn('ENTRYPOINT ["gigastt"]', stages['default'])

    def test_cpu_and_cuda_runtime_include_verified_opura_notices(self):
        notice_dir = 'packaging/notices/opura-0.2.14'
        expected = {
            'LICENSE': '36a17a657e71cac2a86e46bea3957b3a3fac4ada2e3c918de4d2253b2b52db12',
            'THIRD_PARTY_NOTICES.md': '7e382e1c7dcc128a693f4b5fb9d82b93828864f05d29fb5db548b5edb2457e57',
        }
        syom_dir = 'packaging/notices/syom-0.10.3'
        syom_expected = {
            'LICENSE': 'a708941648b86e87f6952dd0c3c95d68cfdb3eded139b6e7ac2a3fc822a815c4',
            'NOTICE': '805cbd0fec63300eae0ae840b9b2d901b864582d78365b69579a469c406982aa',
        }
        unlace_dir = 'packaging/notices/unlace-0.2.5'
        unlace_digest = '6fe69a291ac51ce0bd3e3db5bdac713a2546071508a7ee6eb012397c83587f3a'
        context = (ROOT / '.dockerignore').read_text().splitlines()
        for source in ['scripts/stage-opura-notices.py', *(f'{notice_dir}/{name}' for name in expected),
                       *(f'{syom_dir}/{name}' for name in syom_expected), f'{unlace_dir}/LICENSE']:
            self.assertIn(f'!{source}', context)
        for dockerfile in ('Dockerfile', 'Dockerfile.cuda'):
            with self.subTest(dockerfile=dockerfile), tempfile.TemporaryDirectory() as temp:
                build = Path(temp)
                lines = (ROOT / dockerfile).read_text().replace('\\\n', '').splitlines()
                # Exercise the exact staging command from the builder, without
                # compiling gigastt or downloading the base image.
                shutil.copy2(ROOT / 'Cargo.lock', build)
                staging = [line for line in lines if line.startswith('RUN python3 scripts/stage-opura-notices.py ')]
                self.assertEqual(len(staging), 1)
                staging_index = lines.index(staging[0])
                for line in lines[:staging_index]:
                    if line.startswith(('COPY scripts/stage-opura-notices.py ', f'COPY {notice_dir}/', f'COPY {syom_dir}/', f'COPY {unlace_dir}/')):
                        sources = shlex.split(line)[1:]
                        destination = build / sources.pop()
                        destination.mkdir(parents=True, exist_ok=True)
                        for source in sources:
                            shutil.copy2(ROOT / source, destination)
                subprocess.run(shlex.split(staging[0])[1:], cwd=build, check=True)
                runtime = lines[max(index for index, line in enumerate(lines) if line.startswith('FROM ')):]
                copies = [line for line in runtime if line.startswith('COPY --from=builder /build/') and 'notices' in line]
                self.assertEqual(len(copies), 1)
                _, _, source, destination = shlex.split(copies[0])
                self.assertEqual(destination, '/usr/local/share/doc/gigastt/notices/')
                runtime_dir = build / 'runtime' / destination.lstrip('/')
                shutil.copytree(build / source.removeprefix('/build/'), runtime_dir)
                copied = runtime_dir / 'opura-0.2.14'
                self.assertEqual({file.name for file in copied.iterdir()}, set(expected))
                for name, digest in expected.items():
                    self.assertEqual(hashlib.sha256((copied / name).read_bytes()).hexdigest(), digest)
                syom_copied = runtime_dir / 'syom-0.10.3'
                self.assertEqual({file.name for file in syom_copied.iterdir()}, set(syom_expected))
                for name, digest in syom_expected.items():
                    self.assertEqual(hashlib.sha256((syom_copied / name).read_bytes()).hexdigest(), digest)
                unlace_copied = runtime_dir / 'unlace-0.2.5'
                self.assertEqual({file.name for file in unlace_copied.iterdir()}, {'LICENSE'})
                self.assertEqual(hashlib.sha256((unlace_copied / 'LICENSE').read_bytes()).hexdigest(), unlace_digest)
                license_path = build / notice_dir / 'LICENSE'
                license_path.write_text('corrupted notice')
                result = subprocess.run(shlex.split(staging[0])[1:], cwd=build, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(b'notice checksum mismatch', result.stderr)
                license_path.unlink()
                result = subprocess.run(shlex.split(staging[0])[1:], cwd=build, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                shutil.copy2(ROOT / notice_dir / 'LICENSE', license_path)
                lockfile = build / 'Cargo.lock'
                lockfile.write_text(lockfile.read_text().replace('name = "opura"\nversion = "0.2.14"',
                                                                 'name = "opura"\nversion = "0.2.15"'))
                result = subprocess.run(shlex.split(staging[0])[1:], cwd=build, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(b'Opura package pin differs', result.stderr)


if __name__ == '__main__':
    unittest.main()
