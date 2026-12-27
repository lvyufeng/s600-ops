#!/usr/bin/env python3
"""Deprecated thin wrapper -> validate_a3_export.py.

The old checker hardcoded board paths and required a real-activation
fixture.  The self-contained validator checks the exported directory against
the HF model and the manifest hashes without any board paths.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.execv(sys.executable, [sys.executable, str(HERE / "validate_a3_export.py")] +
         sys.argv[1:])
