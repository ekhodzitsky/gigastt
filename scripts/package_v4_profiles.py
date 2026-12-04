#!/usr/bin/env python3
"""Source-tree entry point for the bundled supplemental v4 pack installer."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys


installer = Path(__file__).resolve().parents[1] / "crates/gigastt/installer/package_v4_profiles.py"
spec = spec_from_file_location(__name__, installer)
module = module_from_spec(spec)
sys.modules[__name__] = module
spec.loader.exec_module(module)
