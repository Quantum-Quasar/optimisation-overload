"""Deterministic verification entrypoint for `tensor-parallel-async-gemm-rs/`."""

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
    f1 = res["f1_sync_tp"]
    f2 = res["f2_overtiled"]
    c1 = res["c1_flux_rs"]
    c2 = res["c2_asynctp_full"]

    # 1. Exact FP64 parity gates (< 1e-13)
    assert res["rel_l2_col"] < 1e-13, f"Col AG+GEMM parity failed: {res['rel_l2_col']}"
    assert res["rel_l2_row"] < 1e-13, f"Row GEMM+RS parity failed: {res['rel_l2_row']}"

    # 2. High overlap efficiency gates
    assert c1["rs_overlap_eff"] > 0.90, f"Expected >90% RS overlap, got {c1['rs_overlap_eff']}"
    assert c2["ag_rs_overlap_eff"] > 0.95, f"Expected >95% AG+RS overlap, got {c2['ag_rs_overlap_eff']}"
    assert c1["tc_utilization"] == 1.0
    assert c2["tc_utilization"] == 1.0
    assert f2["tc_utilization"] <= 0.35

    # 3. Dominance over F1 and F2
    speedup_c1_f1 = f1["step_ms"] / c1["step_ms"]
    speedup_c2_f1 = f1["step_ms"] / c2["step_ms"]
    speedup_c2_f2 = f2["step_ms"] / c2["step_ms"]
    assert speedup_c1_f1 > 1.19
    assert speedup_c2_f1 > 1.50
    assert speedup_c2_f2 > 1.89
    assert f2["step_ms"] > f1["step_ms"]  # Over-tiling is even worse than sync TP!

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

    print("PASS: tensor-parallel-async-gemm-rs")
    print(f"  C1 Flux-TilePipe-RS step_ms: {c1['step_ms']:.3f} ms (RS overlap={c1['rs_overlap_eff']*100:.2f}%, {speedup_c1_f1:.2f}x vs F1)")
    print(f"  C2 AsyncTP-Full step_ms:     {c2['step_ms']:.3f} ms (AG+RS overlap={c2['ag_rs_overlap_eff']*100:.2f}%, {speedup_c2_f1:.2f}x vs F1, {speedup_c2_f2:.2f}x vs F2)")
    print(f"  F1 Sync-TP-Bulk step_ms:     {f1['step_ms']:.3f} ms (0% overlap)")
    print(f"  F2 OverTiled-256 step_ms:    {f2['step_ms']:.3f} ms (TC util={f2['tc_utilization']:.2f})")
    print(f"  FP64 Parity relL2 (Col/Row): {res['rel_l2_col']:.3e} / {res['rel_l2_row']:.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
