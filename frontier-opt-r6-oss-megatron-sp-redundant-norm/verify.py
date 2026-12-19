"""
Standalone verification script for frontier-opt-r6-oss-megatron-sp-redundant-norm.
Verifies:
  1. Pure Lean 4 proofs (`proofs.lean`) via `/home/spark/.elan/bin/lean`
     (zero Mathlib, zero sorry, zero custom axioms, >=10 theorems).
  2. Deterministic simulator (`sim.py`) across TP = 2, 4, 8, 16:
     - Exact FP64 forward & backward parity (< 1e-12 on Z, dX, dW_row, dW_col, d_gamma, d_beta).
     - Exact zero communication overhead (sp_comm_bytes == tp_comm_bytes).
     - Exact TP-fold activation memory reduction & (TP-1)/TP norm FLOP elimination.
     - Graveyard checks (G1 missing LayerNorm wgrad AllReduce >60% error; G4 inter-node TP=16 latency cliff >9x).
Exits 0 on PASS.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time

import sim

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
LEAN_BIN = "/home/spark/.elan/bin/lean"


def check_lean_proofs() -> int:
    proofs_path = os.path.join(LAB_DIR, "proofs.lean")
    with open(proofs_path, "r", encoding="utf-8") as f:
        src = f.read()

    code_only = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    code_only = re.sub(r"--.*", "", code_only)
    assert "import Mathlib" not in code_only, "Forbidden Mathlib import found"
    assert not re.search(r"\bsorry\b", code_only), "Forbidden sorry found"
    assert not re.search(r"^\s*axiom\b", code_only, flags=re.MULTILINE), "Forbidden custom axiom found"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code_only, flags=re.MULTILINE)
    assert len(theorems) >= 10, f"Expected >=10 theorems, found {len(theorems)}"

    proc = subprocess.run(
        [LEAN_BIN, proofs_path],
        cwd=LAB_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    return len(theorems)


def check_simulation() -> dict:
    res = sim.run_full_benchmark()
    for r in res["parity"]:
        assert r.fwd_max_err < 1e-12
        assert r.dx_max_err < 1e-12
        assert r.dw_row_max_err < 1e-12
        assert r.dw_col_max_err < 1e-12
        assert r.dgamma_max_err < 1e-12
        assert r.dbeta_max_err < 1e-12
        assert r.comm_overhead_bytes == 0
        assert r.sp_comm_bytes == r.tp_comm_bytes
        assert r.act_mem_reduction_x == float(r.tp)
        assert r.g1_missing_wgrad_sync_rel_err > 0.60

    sc_by_tp = {s["tp"]: s for s in res["scaling_70b"]}
    assert sc_by_tp[8]["act_mem_saved_gb"] > 65.0
    assert sc_by_tp[8]["norm_flops_eliminated_pct"] == 87.5
    assert sc_by_tp[16]["comm_ms_per_layer"] > 9.0 * sc_by_tp[8]["comm_ms_per_layer"]
    return res


def main() -> int:
    t0 = time.perf_counter()
    n_thms = check_lean_proofs()
    res = check_simulation()
    elapsed = time.perf_counter() - t0

    p8 = [r for r in res["parity"] if r.tp == 8][0]
    s8 = [s for s in res["scaling_70b"] if s["tp"] == 8][0]
    s16 = [s for s in res["scaling_70b"] if s["tp"] == 16][0]
    max_err_all = max(
        max(r.fwd_max_err, r.dx_max_err, r.dw_row_max_err, r.dw_col_max_err, r.dgamma_max_err, r.dbeta_max_err)
        for r in res["parity"]
    )

    print(f"[PASS] Lean 4 verification: {n_thms} pure Init theorems (0 sorry, 0 axioms, 0 Mathlib)")
    print(
        f"[PASS] Exact FP64 fwd/bwd parity across TP=2..16: max_err={max_err_all:.2e} (< 1e-12), "
        f"comm_overhead=0 B"
    )
    print(
        f"[PASS] 70B @ TP=8: SP-region act mem {s8['act_mem_gb_tp']:.3f} -> {s8['act_mem_gb_sp']:.3f} GB/GPU "
        f"(8.0x reduction, {s8['act_mem_saved_gb']:.3f} GB saved, {s8['norm_flops_eliminated_pct']:.1f}% norm FLOPs eliminated)"
    )
    print(
        f"[PASS] Graveyard verified: G1 missing wgrad sync={p8.g1_missing_wgrad_sync_rel_err*100:.2f}% err @ TP=8 | "
        f"G4 inter-node TP=16 comm={s16['comm_ms_per_layer']:.3f} ms vs TP=8 {s8['comm_ms_per_layer']:.3f} ms ({s16['comm_ms_per_layer']/s8['comm_ms_per_layer']:.2f}x) | Runtime: {elapsed:.2f}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
