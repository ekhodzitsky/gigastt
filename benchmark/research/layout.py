"""Locate reviewed source files after grouping the research package."""
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
_GROUPS = ("corpora/russian", "corpora/multilingual", "models", "evaluations", "analysis")


def source_path(anchor: str, name: str) -> Path:
    for group in _GROUPS:
        candidate = _ROOT / group / name
        if candidate.is_file():
            return candidate
    return Path(anchor).with_name(name)
