#!/usr/bin/env python3
"""Deterministic verification entrypoint for quantized-comm-collectives (<25s, exits 0)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent


def check_lean_proofs() -> None:
    lean_file = LAB_DIR / "proofs.lean"
    text = lean_file.read_text()
    # Strip comments before checking for sorry / axiom
    no_block = re.sub(r"/-.*?-/", "", text, flags=re.S)
    no_line = re.sub(r"--.*", "", no_block)
    assert not re.search(r"\bsorry\b", no_line), "Found `sorry` in proofs.lean!"
    assert not re.search(r"\baxiom\b", no_line), "Found custom `axiom` in proofs.lean!"

    lean_bin = shutil.which("lean")
    assert lean_bin is not None, "lean binary not found on PATH"
    proc = subprocess.run([lean_bin, str(lean_file)], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}")
    print("[PASS] Lean 4.36.0 proofs verified (0 sorry, 0 custom axioms)")


def check_benchmarks() -> None:
    proc = subprocess.run(
        [sys.executable, str(LAB_DIR / "run_benchmarks.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    results_path = LAB_DIR / "results.json"
    res = json.loads(results_path.read_text())

    # Key quantitative gates
    p256 = res["numerical_allreduce"]["heavy_tailed_12sigma"]["P=256"]
    assert p256["hr_ef_quant_rounds"] == 1
    assert p256["hop_ring_quant_rounds"] == 255
    assert p256["mse_improvement_hadamard_vs_direct"] >= 10.0
    assert p256["hr_ef_int4_snr_db"] > 35.0
    assert p256["hop_ring_int4_snr_db"] < 8.0

    ef = res["ef_convergence"]
    assert ef["hr_ef_int4"]["conservation_max_err"] < 1e-12
    assert ef["no_ef_int4"]["loss"] > 0.8 * ef["init_loss"]["loss"]

    topo256_64k = res["topology_sweep"]["P=256"]["64KB"]
    topo256_256m = res["topology_sweep"]["P=256"]["256MB"]
    assert topo256_64k["speedup_hr_ef_vs_hier_bf16"] < 1.0  # tiny-message slowdown
    assert topo256_256m["speedup_hr_ef_vs_hier_bf16"] > 1.5
    assert topo256_256m["ib_reduction_hr_ef"] > 3.7

    print(f"[PASS] Deterministic benchmarks verified ({res['elapsed_sec']}s)")


def check_pytest() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(LAB_DIR / "tests")],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"pytest failed:\n{proc.stdout}\n{proc.stderr}")
    print(f"[PASS] pytest suite passed: {proc.stdout.strip().splitlines()[-1]}")


def main() -> None:
    t0 = time.perf_counter()
    check_benchmarks()
    check_pytest()
    check_lean_proofs()
    elapsed = time.perf_counter() - t0
    print(f"ALL VERIFICATION GATES PASSED in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
