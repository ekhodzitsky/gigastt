"""Research package preserving the historical cross-experiment imports."""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
for _group in ("corpora/russian", "corpora/multilingual", "models", "evaluations", "analysis"):
    _directory = str(_ROOT / _group)
    if _directory not in sys.path:
        sys.path.insert(0, _directory)
