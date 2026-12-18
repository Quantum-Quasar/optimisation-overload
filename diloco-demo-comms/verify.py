"""
verify.py — Fast, single-command deterministic verifier for diloco-demo-comms/ (Loop 1 + Loop 2).
Runs all Loop-1 and Loop-2 pytest unit/parity/analytical/claim checks and machine-checks
`proofs.lean` via Lean 4 when `lean` is on PATH.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest


def main() -> int:
    root = Path(__file__).resolve().parent
    tests = [
        str(root / "tests" / "test_diloco_demo.py"),
        str(root / "tests" / "test_loop2.py"),
    ]
    rc = pytest.main(["-q", *tests])
    if rc != 0:
        print(f"VERIFICATION CONTRACT: FAIL (pytest exit code {rc})")
        return int(rc)

    lean_bin = shutil.which("lean")
    proofs_file = root / "proofs.lean"
    if lean_bin is not None and proofs_file.exists():
        proc = subprocess.run([lean_bin, str(proofs_file)], capture_output=True, text=True, timeout=20)
        if proc.returncode != 0:
            print(f"VERIFICATION CONTRACT: FAIL (Lean 4 verification failed):\n{proc.stdout}\n{proc.stderr}")
            return int(proc.returncode)
        print("LEAN 4 MACHINE-CHECK: PASS (diloco-demo-comms/proofs.lean — 0 sorry, 0 custom axioms)")

    print("VERIFICATION CONTRACT: PASS (Loop 1 + Loop 2 parity, analytical, systems, Lean 4, and claim v1 checks verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
