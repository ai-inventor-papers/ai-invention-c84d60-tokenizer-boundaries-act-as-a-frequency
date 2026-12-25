#!/usr/bin/env python3
"""Root entry point for the pre-registered tokenizer-boundary experiment.

Runs the full method plus boundary/baseline comparisons in src/aiiexp/ and
writes the complete exp_gen_sol_out result to full_method_out.json.
See README.md for the exact commands and reproducibility.md for environment.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from aiiexp.method import main  # type: ignore  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
