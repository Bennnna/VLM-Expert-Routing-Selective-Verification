#!/usr/bin/env python3
"""Reproduce Table 3 question-only routing baselines (5-fold CV) directly from S1."""

from __future__ import annotations

import sys
from pathlib import Path

from vlm_routing.cli import main

if __name__ == "__main__":
    extra = sys.argv[1:]
    if not extra:
        default_zip = Path(__file__).resolve().parents[1] / "artifacts/Supplementary_File_S1.zip"
        raise SystemExit(main(["compare-routers", "--s1-zip", str(default_zip)]))
    raise SystemExit(main(["compare-routers", *extra]))
