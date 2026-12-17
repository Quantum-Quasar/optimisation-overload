"""
verify.py — Fast, single-command deterministic verifier for diloco-demo-comms/.
Runs all pytest unit/parity/analytical/claim checks and prints a clean PASS/FAIL summary.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest


def main() -> int:
    root = Path(__file__).resolve().parent
    rc = pytest.main(["-q", str(root / "tests" / "test_diloco_demo.py")])
    if rc == 0:
        print("VERIFICATION CONTRACT: PASS (all parity, analytical, and claim checks verified)")
    else:
        print(f"VERIFICATION CONTRACT: FAIL (pytest exit code {rc})")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
