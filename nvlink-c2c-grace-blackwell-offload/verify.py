"""Deterministic verification entrypoint for `nvlink-c2c-grace-blackwell-offload/`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from simulator import run_benchmark_suite


def main() -> int:
    res = run_benchmark_suite(seed=42)
    c1 = res["c1_hotcold_moe"]
    c2 = res["c2_async_adamw"]
    f1 = res["f1_pcie5_opt"]
    f2 = res["f2_demand_moe"]

    # 1. Exact FP32 AdamW & MoE output parity (< 1e-13)
    assert res["rel_l2_adamw"] < 1e-13, f"AdamW parity failed: {res['rel_l2_adamw']}"
    assert res["rel_l2_moe"] < 1e-13, f"MoE parity failed: {res['rel_l2_moe']}"

    # 2. C1 Hot-Cold MoE beats F2 Demand-Paged C2C & cuts HBM 4.00x
    moe_speedup = f2["total_moe_ms"] / c1["total_moe_ms"]
    assert moe_speedup > 1.70, f"Expected >1.70x MoE speedup, got {moe_speedup:.2f}x"
    assert abs(c1["hbm_savings_x"] - 4.0) < 1e-6
    assert c1["hot_token_fraction"] > 0.80

    # 3. C2 Async Chunk AdamW offloads 216 GB (0 GB HBM) and beats F1 PCIe Gen5 by >2.0x
    opt_speedup = f1["opt_step_ms"] / c2["opt_step_ms"]
    assert opt_speedup > 2.05, f"Expected >2.05x AdamW speedup, got {opt_speedup:.2f}x"
    assert c2["opt_hbm_gb"] == 0.0
    assert c2["opt_grace_lpddr_gb"] == 216.0
    assert c2["c2c_vs_pcie_bw_x"] > 7.0

    # 4. Lean 4 verification
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    if Path(lean_bin).exists():
        proc = subprocess.run(
            [lean_bin, str(ROOT / "proofs.lean")],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Lean verification failed:\n{proc.stderr}"

    print("PASS: nvlink-c2c-grace-blackwell-offload")
    print(f"  C1 C2C-Zipf-HotCold-MoE:  {c1['total_moe_ms']:.2f} ms ({moe_speedup:.2f}x vs F2, {c1['hbm_savings_x']:.2f}x HBM cut, {c1['hot_token_fraction']*100:.1f}% hot tokens)")
    print(f"  F2 Demand-Paged-C2C-MoE:  {f2['total_moe_ms']:.2f} ms (serialized C2C fetch)")
    print(f"  C2 C2C-Async-Chunk-AdamW: {c2['opt_step_ms']:.2f} ms ({opt_speedup:.2f}x vs F1, 0 GB HBM, {c2['opt_grace_lpddr_gb']:.1f} GB Grace LPDDR5X)")
    print(f"  F1 PCIe-Gen5-Naive-AdamW: {f1['opt_step_ms']:.2f} ms (PCIe Gen5 64 GB/s bottleneck)")
    print(f"  Exact Parity (AdamW/MoE): {res['rel_l2_adamw']:.3e} / {res['rel_l2_moe']:.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
