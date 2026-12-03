"""Shared file identity checks for pinned ASR model provisioning."""
import hashlib
from pathlib import Path


ASSETS_FILE = Path(__file__).with_name('asr-performance-assets.json')


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_model_file(path, checksum, label):
    if not path.is_file():
        raise ValueError(f'missing model file: {label}')
    if digest(path) != checksum:
        raise ValueError(f'unpinned model: {label}')


def require_no_manifest(directory, head):
    # The legacy downloader owns manifest validation, including dangling links.
    try:
        (directory / 'manifest.toml').lstat()
    except FileNotFoundError:
        return
    raise ValueError(f'manifest present: {head}/manifest.toml')
