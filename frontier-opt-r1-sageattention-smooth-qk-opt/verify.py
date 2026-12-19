"""Full deterministic verification suite for `frontier-opt-r1-sageattention-smooth-qk-opt`.

Verifies:
1. Pure Lean 4 `Init` proofs via `/home/spark/.elan/bin/lean proofs.lean` (>=8 theorems, 0 sorry, 0 Mathlib, 0 axioms).
2. Exact FP64 algebraic shift-invariance (`< 1e-13`) for K/V smoothing and deferred softmax rescaling.
3. Quantization RMSE reduction (`>= 5x` vs Naive INT8) and cosine similarity (`>= 0.99999`) under LLM channel outliers.
4. Non-MMA rescale/dequant/division op elimination (`47.8%–49.8%` across 1K–32K).
Exits 0 on PASS.
"""

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from sim import run_accuracy_benchmark, run_flop_savings_sweep


def verify_lean() -> int:
    lean_file = HERE / "proofs.lean"
    assert lean_file.exists(), "Missing proofs.lean"
    raw = lean_file.read_text()
    code_only = re.sub(r"/-.*?-/", "", raw, flags=re.S)
    code_only = re.sub(r"--.*", "", code_only)
    assert "sorry" not in code_only, "proofs.lean contains sorry"
    assert "import Mathlib" not in code_only, "proofs.lean must not import Mathlib"
    assert "axiom " not in code_only, "proofs.lean contains custom axioms"

    thm_count = len(re.findall(r"^\s*theorem\s+", code_only, flags=re.M))
    assert thm_count >= 8, f"Expected >=8 public theorems, found {thm_count}"

    lean_bin = "/home/spark/.elan/bin/lean"
    if not os.path.exists(lean_bin):
        found = shutil.which("lean")
        assert found is not None, "Lean binary not found"
        lean_bin = found

    proc = subprocess.run([lean_bin, str(lean_file)], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, f"Lean check failed:\n{proc.stderr}\n{proc.stdout}"
    print(f"[PASS] Lean 4 proofs verified ({thm_count} public Init theorems, 0 sorry, 0 custom axioms)")
    return thm_count


def _row(rows: list[dict], method: str) -> dict:
    for r in rows:
        if r["method"] == method:
            return r
    raise KeyError(method)


def main() -> int:
    t0 = time.time()
    verify_lean()

    acc = run_accuracy_benchmark(seq_len=512, head_dim=128, seed=42)
    assert acc["fp64_smooth_kv_max_err"] < 1e-13
    assert acc["fp64_deferred_rescale_max_err"] < 1e-13
    print(
        f"[PASS] Exact FP64 parity: Smooth-KV max_err={acc['fp64_smooth_kv_max_err']:.3e} (<1e-13), "
        f"Deferred-Rescale max_err={acc['fp64_deferred_rescale_max_err']:.3e} (<1e-13)"
    )

    rows = acc["rows"]
    naive = _row(rows, "Naive-PerWarp-INT8-Raw")
    sage1 = _row(rows, "SageAttention-SmoothK")
    sage2 = _row(rows, "SageAttention2++-SmoothKV")
    int4 = _row(rows, "Naive-INT4-Raw")
    pt = _row(rows, "PerTensor-INT8-Raw")

    assert sage2["rmse_reduction_vs_naive"] >= 5.0
    assert sage1["rmse"] < naive["rmse"]
    assert sage2["cosine_sim"] >= 0.99999
    assert int4["cosine_sim"] < 0.99
    print(
        f"[PASS] Quantization accuracy: SageAttention2++ RMSE={sage2['rmse']:.6f} (Cos={sage2['cosine_sim']:.6f}, "
        f"{sage2['rmse_reduction_vs_naive']:.2f}x lower than Naive INT8 {naive['rmse']:.6f}; "
        f"K energy cut {acc['k_energy_reduction_x']:.2f}x, K range cut {acc['k_range_reduction_x']:.2f}x)"
    )
    print(
        f"[PASS] Graveyard probes: PerTensor-INT8 RMSE={pt['rmse']:.6f} | "
        f"Naive-INT4 RMSE={int4['rmse']:.6f} (Cos={int4['cosine_sim']:.6f})"
    )

    sweep = run_flop_savings_sweep(head_dim=128, block_r=64, block_c=64)
    assert sweep[0]["eliminated_ops_pct"] > 47.0
    assert sweep[-1]["eliminated_ops_pct"] > 49.5
    print(
        f"[PASS] Non-MMA op elimination: 1K={sweep[0]['eliminated_ops_pct']:.2f}% -> "
        f"32K={sweep[-1]['eliminated_ops_pct']:.2f}% ({sweep[-1]['eliminated_divs_per_row']} divs/row eliminated)"
    )

    elapsed = time.time() - t0
    print(f"[PASS] All verification gates passed in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
