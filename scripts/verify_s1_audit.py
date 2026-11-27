#!/usr/bin/env python3
"""Independently verify Tables 1, 2, 4, 5 and Propositions 1–2 from Supplementary File S1."""

from __future__ import annotations

import sys
from pathlib import Path

from vlm_routing.cli import main

if __name__ == "__main__":
    s1_arg = sys.argv[1:]
    if not s1_arg:
        default_zip = Path(__file__).resolve().parents[1] / "artifacts/Supplementary_File_S1.zip"
        raise SystemExit(main(["verify-s1", "--s1-zip", str(default_zip)]))
    raise SystemExit(main(["verify-s1", *s1_arg]))
