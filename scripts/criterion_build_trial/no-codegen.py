#!/usr/bin/env python3
"""Prevent a metadata tool from invoking compiler code generation."""
import json
import os
from pathlib import Path
import sys

args = sys.argv[1:]
allow = (args in (["-vV"], ["--version"]) or
         (any(a.startswith("--print") for a in args) and
          not any(a.startswith(("--emit", "--out-dir", "-o")) for a in args)))
with Path(os.environ["RUSTC_INVOCATIONS"]).open("a") as scratch:
    scratch.write(json.dumps(dict(allow=allow, arguments=args)) + "\n")
if not allow:
    sys.exit("NO-CODEGEN GUARD rejected a physical compilation invocation")
rustc = os.environ["FROZEN_RUSTC"]
os.execv(rustc, [rustc, *args])
