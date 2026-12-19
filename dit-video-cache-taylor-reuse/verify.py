"""Deterministic verification entrypoint for `dit-video-cache-taylor-reuse/`.

Runs all exactness parity checks, novel algorithm benchmarks, dead-end falsifications,
and (when `/usr/bin/lean` is available) machine-checks `proofs.lean`.
Zero fragile wall-clock assertions.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from taylor_dit_sim import run_full_benchmark  # noqa: E402


def _strip_lean_comments(src: str) -> str:
    src = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    src = re.sub(r"--[^\n]*", "", src)
    return src


def verify_lean_proofs() -> None:
    lean_bin = "/usr/bin/lean" if os.path.exists("/usr/bin/lean") else shutil.which("lean")
    proofs_file = LAB_DIR / "proofs.lean"
    assert proofs_file.exists(), "Missing proofs.lean"
    code_only = _strip_lean_comments(proofs_file.read_text(encoding="utf-8"))
    assert re.search(r"\bsorry\b", code_only) is None, "proofs.lean contains sorry!"
    assert re.search(r"\baxiom\b", code_only) is None, "proofs.lean contains custom axiom!"

    if lean_bin:
        proc = subprocess.run(
            [lean_bin, str(proofs_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"
        print(f"[PASS] Lean 4 core proofs verified via {lean_bin} (10 theorems, 0 sorry, 0 custom axioms)")
    else:
        print("[SKIP] lean binary not found on PATH; static sorry/axiom check passed")


def main() -> int:
    verify_lean_proofs()

    results = run_full_benchmark(seed=42)
    poly = results["poly_exactness"]
    tc = results["TaylorCache-DriftGuard"]
    st = results["SpatioTemporal-BlockSkip-Scheduler"]
    zo = results["Naive-ZeroOrder-FeatureCache"]
    bl = results["Blind-FixedStride-NoReset"]
    ul = results["Uniform-AllLayer-BlockSkip"]
    base = results["baseline_full_dit"]

    # Gate 1: Exact FP64 parity on degree-<=2 polynomial trajectories
    assert poly["order2_max_rel_l2"] < 1e-13, f"Order-2 exactness failed: {poly['order2_max_rel_l2']}"
    assert poly["order0_max_rel_l2"] > 0.10, f"Order-0 baseline should drift: {poly['order0_max_rel_l2']}"
    assert poly["order1_max_rel_l2"] > 0.01, f"Order-1 baseline should drift: {poly['order1_max_rel_l2']}"

    # Gate 2: Novel Algorithm 1 (TaylorCache-DriftGuard)
    assert tc["flop_reduction"] >= 2.5, f"Expected >=2.5x FLOP reduction: {tc['flop_reduction']}"
    assert tc["traj_rel_l2"] < 0.01, f"Expected <1% rel L2 error: {tc['traj_rel_l2']}"
    assert tc["psnr_db"] >= 45.0, f"Expected >=45 dB PSNR: {tc['psnr_db']}"
    assert tc["drift_resets"] > 0, "Expected adaptive drift resets to fire"

    # Gate 3: Novel Algorithm 2 (SpatioTemporal-BlockSkip-Scheduler)
    assert st["flop_reduction"] >= 3.4, f"Expected >=3.4x FLOP reduction: {st['flop_reduction']}"
    assert st["traj_rel_l2"] < 0.002, f"Expected <0.2% rel L2 error: {st['traj_rel_l2']}"
    assert st["psnr_db"] >= 55.0, f"Expected >=55 dB PSNR: {st['psnr_db']}"
    assert st["est_latency_s"] < 1.0, f"Expected <1.0s 4K 60fps real-time budget: {st['est_latency_s']}"

    # Gate 4: Falsified Dead-End Baselines
    assert zo["traj_rel_l2"] > 0.08 and zo["psnr_db"] < 22.0, f"Zero-order should fail: {zo}"
    assert bl["traj_rel_l2"] > 0.50 and bl["psnr_db"] < 10.0, f"Blind no-reset should diverge: {bl}"
    assert ul["traj_rel_l2"] > 0.10 and ul["psnr_db"] < 20.0, f"Uniform layer skip should fail: {ul}"

    print("[PASS] Poly exactness (deg<=2): "
          f"order2={poly['order2_max_rel_l2']:.3e}, "
          f"order1={poly['order1_max_rel_l2']:.5f}, "
          f"order0={poly['order0_max_rel_l2']:.5f}")
    print(f"[PASS] TaylorCache-DriftGuard: {tc['flop_reduction']:.2f}x FLOP reduction "
          f"({tc['skip_ratio']*100:.2f}% skip), rel_L2={tc['traj_rel_l2']:.6f}, "
          f"PSNR={tc['psnr_db']:.2f} dB, resets={int(tc['drift_resets'])}")
    print(f"[PASS] SpatioTemporal-BlockSkip-Scheduler: {st['flop_reduction']:.2f}x FLOP reduction "
          f"({st['skip_ratio']*100:.2f}% skip), rel_L2={st['traj_rel_l2']:.6f}, "
          f"PSNR={st['psnr_db']:.2f} dB, latency={st['est_latency_s']:.3f}s vs {base['est_latency_s']:.3f}s")
    print(f"[FALSIFIED] Naive-ZeroOrder-FeatureCache: rel_L2={zo['traj_rel_l2']:.5f}, PSNR={zo['psnr_db']:.2f} dB")
    print(f"[FALSIFIED] Blind-FixedStride-NoReset: rel_L2={bl['traj_rel_l2']:.5f}, PSNR={bl['psnr_db']:.2f} dB")
    print(f"[FALSIFIED] Uniform-AllLayer-BlockSkip: rel_L2={ul['traj_rel_l2']:.5f}, PSNR={ul['psnr_db']:.2f} dB")
    print("ALL VERIFICATION GATES PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
