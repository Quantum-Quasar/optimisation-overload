"""Deterministic verification entrypoint for `dp-sgd-microbatch-clipping-accounting/`.

Checks:
  1. Exact numerical parity (<1e-12 FP64) between Ghost Clipping, Naive Per-Example
     Materialization, and Microbatch-1 (including 3D sequence Gram trick).
  2. Exact clipping L2 sensitivity cap (<= C = 1.0) & 256.0x memory reduction at B=256.
  3. Tight Subsampled Gaussian RDP accountant vs Basic & Advanced composition across T=100..5000.
  4. DP-SGD privacy-utility curve & graveyard over-clipping collapse (C=0.01 -> ~50% random).
  5. Pure Lean 4 core proofs (`proofs.lean`, 10 main theorems, 0 sorry, 0 custom axioms).

Exits 0 on PASS.
"""

from __future__ import annotations

import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import run_full_benchmark


def check_lean_proofs() -> tuple[bool, str]:
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    text = proofs_path.read_text(encoding="utf-8")

    code_only = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
    code_only = re.sub(r"--.*", "", code_only)
    if re.search(r"\bsorry\b", code_only):
        return False, "proofs.lean contains `sorry`"
    if re.search(r"^\s*axiom\b", code_only, flags=re.MULTILINE):
        return False, "proofs.lean contains custom `axiom`"
    if "import Mathlib" in code_only:
        return False, "proofs.lean imports Mathlib"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_]+)", code_only, flags=re.MULTILINE)
    if len(theorems) < 8:
        return False, f"Expected >= 8 theorems, found {len(theorems)}"

    elan_lean = Path("/home/spark/.elan/bin/lean")
    lean_bin = str(elan_lean) if elan_lean.exists() else shutil.which("lean")
    if lean_bin is None:
        return False, "lean binary not found"

    proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        return False, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    return True, f"PASS ({len(theorems)} theorems verified, 0 sorry, 0 axioms)"


def main() -> int:
    t0 = time.perf_counter()
    print("=== Verifying dp-sgd-microbatch-clipping-accounting ===")

    res = run_full_benchmark(seed=2026)
    p = res["parity"]
    comp = res["composition"]
    pu = res["privacy_utility"]

    # 1. Exact numerical parity & sensitivity cap
    assert p["norm_max_abs_err"] < 1e-12
    assert p["grad_w1_max_abs_err"] < 1e-13
    assert p["grad_w2_max_abs_err"] < 1e-13
    assert p["mb1_grad_w1_max_abs_err"] < 1e-13
    assert p["seq3d_norm_max_abs_err"] < 1e-12
    assert p["max_clipped_example_norm"] <= 1.0 + 1e-6
    assert p["llm_4096_b256_mem_reduction_x"] == 256.0
    assert p["ghost_vs_mb1_cpu_speedup_x"] > 3.0
    print(
        f"[PASS] Exact GhostClip parity: norm_err={p['norm_max_abs_err']:.2e}, "
        f"grad_err={p['grad_w1_max_abs_err']:.2e}, seq3d_err={p['seq3d_norm_max_abs_err']:.2e}; "
        f"mem={p['llm_4096_b256_mem_reduction_x']:.0f}x reduction (16.0->0.0625 GiB), "
        f"CPU speedup vs MB1={p['ghost_vs_mb1_cpu_speedup_x']:.1f}x"
    )

    # 2. RDP accountant tightness
    by_t = {r["steps"]: r for r in comp}
    assert by_t[100]["rdp_eps"] < 1.2
    assert by_t[5000]["rdp_eps"] < 2.5
    assert by_t[1000]["rdp_tighter_vs_basic_x"] > 1000.0
    assert by_t[5000]["rdp_tighter_vs_basic_x"] > 4000.0
    print(
        f"[PASS] Tight RDP accounting (q=256/50K, sigma=1.1, delta=1e-5): "
        f"T=100 eps={by_t[100]['rdp_eps']:.3f}, T=1000 eps={by_t[1000]['rdp_eps']:.3f}, "
        f"T=5000 eps={by_t[5000]['rdp_eps']:.3f} ({by_t[5000]['rdp_tighter_vs_basic_x']:.0f}x tighter vs Basic)"
    )

    # 3. Privacy-utility curve & graveyard checks
    assert pu["non_private"]["val_acc_pct"] > 88.0
    assert pu["ghost_sigma_1.1"]["val_acc_pct"] > 85.0
    assert pu["ghost_sigma_1.1"]["rdp_eps_delta_1e5"] < 1.0
    assert pu["ghost_sigma_2.0"]["val_acc_pct"] > 84.0
    assert pu["ghost_sigma_2.0"]["rdp_eps_delta_1e5"] < 0.30
    assert pu["ghost_sigma_2.0"]["rdp_eps_delta_1e5"] < pu["ghost_sigma_0.8"]["rdp_eps_delta_1e5"]
    assert pu["overclipped_c0.01"]["val_acc_pct"] < 55.0
    assert not math.isfinite(pu["batch_clip_invalid_dp"]["rdp_eps_delta_1e5"])
    print(
        f"[PASS] Privacy-utility (120 steps): NonPriv={pu['non_private']['val_acc_pct']:.2f}%, "
        f"GhostClip sigma=1.1 {pu['ghost_sigma_1.1']['val_acc_pct']:.2f}% (eps={pu['ghost_sigma_1.1']['rdp_eps_delta_1e5']:.3f}), "
        f"sigma=2.0 {pu['ghost_sigma_2.0']['val_acc_pct']:.2f}% (eps={pu['ghost_sigma_2.0']['rdp_eps_delta_1e5']:.3f}), "
        f"Overclipped C=0.01 collapsed to {pu['overclipped_c0.01']['val_acc_pct']:.2f}%"
    )

    # 4. Lean 4 proofs
    ok, msg = check_lean_proofs()
    assert ok, msg
    print(f"[PASS] Lean 4 proofs: {msg}")

    dt = time.perf_counter() - t0
    print(f"\nALL CHECKS PASSED in {dt:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
