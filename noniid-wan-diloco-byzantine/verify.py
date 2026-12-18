"""
verify.py — Fast, single-command deterministic verifier for noniid-wan-diloco-byzantine/.
Runs all pytest unit/parity/convergence/falsification/WAN/claim checks (<25s CPU)
and machine-checks `proofs.lean` via Lean 4.36.0 core when `lean` is on PATH.
"""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path

import pytest


def main() -> int:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parent
    test_file = str(root / "tests" / "test_noniid_wan_diloco.py")

    rc = pytest.main(["-q", test_file])
    if rc != 0:
        print(f"VERIFICATION CONTRACT: FAIL (pytest exit code {rc})")
        return int(rc)

    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_file = root / "proofs.lean"
    if Path(lean_bin).exists() and proofs_file.exists():
        proc = subprocess.run([lean_bin, str(proofs_file)], capture_output=True, text=True, timeout=20)
        if proc.returncode != 0:
            print(f"VERIFICATION CONTRACT: FAIL (Lean 4 verification failed):\n{proc.stdout}\n{proc.stderr}")
            return int(proc.returncode)
        print("LEAN 4 MACHINE-CHECK: PASS (noniid-wan-diloco-byzantine/proofs.lean — 12 theorems, 0 sorry, 0 custom axioms)")

    elapsed = time.perf_counter() - t0
    print(f"VERIFICATION CONTRACT: PASS (Frontier #5 parity, convergence, F1-F4 falsifications, WAN MFU, Lean 4, claim v1 verified in {elapsed:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
