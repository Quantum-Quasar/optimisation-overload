"""Deterministic verification entrypoint for `equi-gnn-spherical-harmonics-opt/`.
Exits 0 on PASS, non-zero on FAIL. No fragile wall-clock assertions.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_experiments  # noqa: E402


def main() -> int:
    res = run_all_experiments(seed=42)

    # 1. Exact FP64 parity & SO(3) equivariance for Gaunt-Fused-SO2-TP
    assert res["so2_max_err"] < 1e-13, f"SO2 parity failed: {res['so2_max_err']}"
    assert res["so2_equiv_err"] < 1e-13, f"SO2 equivariance failed: {res['so2_equiv_err']}"

    # 2. Exact FP64 parity & triple pruning for BlockSparse-Gaunt-ChannelMix
    assert res["bs_max_err"] < 1e-13, f"BlockSparse parity failed: {res['bs_max_err']}"
    assert res["bs_stats"]["valid_gaunt_triples"] == 42, res["bs_stats"]
    assert res["bs_stats"]["pruned_triples"] == 83, res["bs_stats"]

    # 3. Falsified baselines verified
    assert res["trunc_rel_err"] > 0.90, f"Expected severe truncation error, got {res['trunc_rel_err']}"
    assert res["quad_rel_err"] > 0.999, f"Expected 100% quadrupole error, got {res['quad_rel_err']}"
    assert res["fp16_equiv_err"] > 1e-4, f"Expected FP16 equivariance drift, got {res['fp16_equiv_err']}"

    # 4. Roofline speedups (deterministic analytical model, no wall-clock)
    r4 = res["roof_l4"]
    r6 = res["roof_l6"]
    sp4_b200 = r4["Dense-Unfused-CG-HBM"].b200_ms / r4["Gaunt-Fused-SO2-TP"].b200_ms
    sp6_b200 = r6["Dense-Unfused-CG-HBM"].b200_ms / r6["Gaunt-Fused-SO2-TP"].b200_ms
    assert sp4_b200 >= 25.0, f"Expected >=25x L=4 speedup, got {sp4_b200}"
    assert sp6_b200 >= 49.0, f"Expected >=49x L=6 speedup, got {sp6_b200}"
    assert r4["BlockSparse-Gaunt-ChannelMix"].ai_flop_per_byte > 5.0 * r4["Dense-Unfused-CG-HBM"].ai_flop_per_byte

    # 5. Optional Lean 4 check if lean binary is available
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        proc = subprocess.run([lean_bin, str(LAB_DIR / "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean proof check failed:\n{proc.stderr}\n{proc.stdout}"

    print(
        f"PASS: equi-gnn-spherical-harmonics-opt | "
        f"SO2_err={res['so2_max_err']:.2e} equiv={res['so2_equiv_err']:.2e} | "
        f"BS_err={res['bs_max_err']:.2e} (42/125 triples) | "
        f"B200_speedup L4={sp4_b200:.1f}x L6={sp6_b200:.1f}x | "
        f"Graveyard: trunc_quad={res['quad_rel_err']:.3f} fp16_equiv={res['fp16_equiv_err']:.2e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
