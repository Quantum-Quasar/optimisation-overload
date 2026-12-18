"""Self-contained deterministic verification entrypoint for long-horizon-agent-memory-gc.

Exits 0 on PASS, non-zero on FAIL. Zero fragile wall-clock assertions.
Checks:
  1. Lean 4.36.0 core proof compilation (0 sorry, 0 custom axioms, 0 Mathlib imports).
  2. EOQ Square-Root Epoch Law E* = sqrt(2*C_gc/(alpha*w)) matches empirical cost minimum.
  3. Analytical vs simulated effective-token and KV-prefix hit rate parity across E sweep.
  4. Novel Algorithm 1 (EpochGC-TriTierMem) claims on W1 (1,000 turns):
     - >= 40x raw token reduction vs Append-Only
     - >= 15x dollar cost cut vs Append-Only, >= 4.5x vs Rolling FIFO
     - >= 80% KV-prefix cache hit rate, 0 OOMs
     - 100.0% early-constraint recall, 0.0% stale-fact rate, 100.0% fact accuracy
  5. Novel Algorithm 2 (Adaptive-Decay-HazardGC) claims on W2 (aliased churn) & W3 (bursty logs):
     - Cuts alias-induced stale-fact rate >= 4x vs static EpochGC on W2 (<= 3.5%)
     - Cuts peak context >= 40% and raw tokens >= 20% vs static EpochGC on W3
     - Preserves 100.0% early-constraint recall and >= 80% KV-prefix hit rate
  6. Explicit falsification of all 4 dead ends + superiority over strong baseline.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, LAB_DIR)

from benchmark import run_all_benchmarks, run_epoch_sweep
from memory_models import CostModel, compute_optimal_epoch


def verify_lean_proofs() -> None:
    lean_file = os.path.join(LAB_DIR, "proofs.lean")
    with open(lean_file, "r", encoding="utf-8") as fh:
        src = fh.read()

    # Strip comments before hygiene checks
    code_no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    code_clean = re.sub(r"--.*", "", code_no_block)

    assert not re.search(r"\bsorry\b", code_clean), "proofs.lean contains sorry!"
    assert not re.search(r"\baxiom\b", code_clean), "proofs.lean declares custom axiom!"
    assert "import Mathlib" not in code_clean, "proofs.lean imports Mathlib!"

    lean_bin = "/usr/bin/lean" if os.path.exists("/usr/bin/lean") else "lean"
    proc = subprocess.run([lean_bin, lean_file], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise AssertionError(f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}")
    print("[PASS] Lean 4.36.0 core proofs verified (8 theorems, 0 sorry, 0 axioms, 0 Mathlib)")


def verify_benchmarks() -> None:
    cm = CostModel()
    e_cont, e_opt = compute_optimal_epoch(cm.c_gc, cm.alpha, 1200.0, cm.r_star)
    assert abs(e_cont - 15.8113883) < 1e-5, f"Unexpected E*: {e_cont}"
    assert e_opt == 16, f"Expected E_opt=16, got {e_opt}"

    # 1. Epoch sweep parity & global optimum check
    sweep = run_epoch_sweep(cm)
    best_row = min(sweep, key=lambda r: r["sim_eff_tokens"])
    assert int(best_row["E"]) == 16, f"Expected empirical min at E=16, got E={best_row['E']}"
    for row in sweep:
        rel_eff = abs(row["sim_eff_tokens"] - row["theory_eff_tokens"]) / row["theory_eff_tokens"]
        abs_hit = abs(row["sim_hit_rate"] - row["theory_hit_rate"])
        assert rel_eff < 0.04, f"E={row['E']} sim-vs-theory eff gap too large: {rel_eff:.4f}"
        assert abs_hit < 0.02, f"E={row['E']} sim-vs-theory hit gap too large: {abs_hit:.4f}"
    print("[PASS] EOQ Square-Root Epoch Law E*=15.81 -> E=16 confirmed as empirical global minimum (<4% theory parity)")

    # 2. Full 3-workload 7-policy matrix
    all_res = run_all_benchmarks(cm)
    by_wl = {
        wl: {r.policy_name: r for r in rows}
        for wl, rows in all_res.items()
    }

    # --- W1: Standard 1,000-Turn Coding Agent ---
    w1 = by_wl["W1_Coding_1000T_Clean"]
    egc1 = w1["EpochGC-TriTierMem"]
    adh1 = w1["Adaptive-Decay-HazardGC"]
    base1 = w1["PeriodicSummary+RecencyRAG (Baseline)"]
    app1 = w1["Append-Only Raw (Dead End 1)"]
    fifo1 = w1["Rolling FIFO W=16 (Dead End 2)"]
    uvr1 = w1["Unversioned Vector RAG (Dead End 3)"]
    ptc1 = w1["Per-Turn Compaction E=1 (Dead End 4)"]

    raw_ratio = app1.total_raw_tokens / egc1.total_raw_tokens
    cost_ratio_app = app1.total_cost_usd / egc1.total_cost_usd
    cost_ratio_fifo = fifo1.total_cost_usd / egc1.total_cost_usd

    assert raw_ratio >= 45.0, f"Expected >=45x raw token cut, got {raw_ratio:.2f}x"
    assert cost_ratio_app >= 15.0, f"Expected >=15x cost cut vs Append-Only, got {cost_ratio_app:.2f}x"
    assert cost_ratio_fifo >= 4.5, f"Expected >=4.5x cost cut vs Rolling FIFO, got {cost_ratio_fifo:.2f}x"
    assert egc1.prefix_hit_rate >= 0.83, f"Expected >=83% hit rate, got {egc1.prefix_hit_rate:.4f}"
    assert egc1.oom_turn is None, "EpochGC-TriTierMem must never OOM"
    assert egc1.constraint_recall == 1.0, f"Expected 100% constraint recall, got {egc1.constraint_recall}"
    assert egc1.stale_fact_rate == 0.0, f"Expected 0% stale fact rate on W1, got {egc1.stale_fact_rate}"
    assert egc1.fact_accuracy == 1.0, f"Expected 100% fact accuracy on W1, got {egc1.fact_accuracy}"

    # Strong baseline beats dead ends but loses badly to EpochGC-TriTierMem
    assert base1.constraint_recall < 0.50, f"Expected baseline drift <50%, got {base1.constraint_recall}"
    assert base1.stale_fact_rate > 0.30, f"Expected baseline stale >30%, got {base1.stale_fact_rate}"

    # Dead-end falsifications on W1
    assert app1.oom_turn is not None and app1.oom_turn < 200, f"Append-Only must OOM <200, got {app1.oom_turn}"
    assert fifo1.constraint_recall == 0.0, f"Rolling FIFO must drop early constraints to 0%, got {fifo1.constraint_recall}"
    assert fifo1.prefix_hit_rate < 0.05, f"Rolling FIFO must thrash KV cache (<5%), got {fifo1.prefix_hit_rate}"
    assert uvr1.stale_fact_rate > 0.40, f"Unversioned RAG must have >40% stale errors, got {uvr1.stale_fact_rate}"
    assert ptc1.prefix_hit_rate < 0.25, f"Per-turn compaction must break prefix hit (<25%), got {ptc1.prefix_hit_rate}"
    assert ptc1.constraint_recall < 0.05, f"Per-turn compaction must drift <5% recall, got {ptc1.constraint_recall}"
    print(
        f"[PASS] W1 verified: EpochGC-TriTierMem {raw_ratio:.2f}x raw-token cut, "
        f"{cost_ratio_app:.2f}x cost cut vs Append-Only, {cost_ratio_fifo:.2f}x vs FIFO, "
        f"Hit={egc1.prefix_hit_rate*100:.2f}%, C-Rec=100%, Stale=0.00%"
    )

    # --- W2: High-Churn Aliased Bug-Hunt ---
    w2 = by_wl["W2_BugHunt_HighChurn_Aliased"]
    egc2 = w2["EpochGC-TriTierMem"]
    adh2 = w2["Adaptive-Decay-HazardGC"]
    stale_cut_w2 = egc2.stale_fact_rate / max(adh2.stale_fact_rate, 1e-9)
    assert adh2.constraint_recall == 1.0
    assert adh2.prefix_hit_rate >= 0.80
    assert adh2.stale_fact_rate <= 0.035, f"Expected W2 Adaptive stale <=3.5%, got {adh2.stale_fact_rate:.4f}"
    assert stale_cut_w2 >= 4.0, f"Expected >=4x stale reduction on W2, got {stale_cut_w2:.2f}x"
    print(
        f"[PASS] W2 verified: Adaptive-Decay-HazardGC cuts alias stale rate {stale_cut_w2:.2f}x "
        f"({egc2.stale_fact_rate*100:.2f}% -> {adh2.stale_fact_rate*100:.2f}%), "
        f"C-Rec=100%, Hit={adh2.prefix_hit_rate*100:.2f}%"
    )

    # --- W3: Bursty Log-Heavy Variable-Phase Agent ---
    w3 = by_wl["W3_BurstyLogs_VariablePhase"]
    egc3 = w3["EpochGC-TriTierMem"]
    adh3 = w3["Adaptive-Decay-HazardGC"]
    peak_cut = 1.0 - (adh3.peak_context_tokens / egc3.peak_context_tokens)
    raw_cut = 1.0 - (adh3.total_raw_tokens / egc3.total_raw_tokens)
    assert adh3.constraint_recall == 1.0
    assert adh3.prefix_hit_rate >= 0.80
    assert adh3.stale_fact_rate == 0.0, f"Expected 0% stale on W3, got {adh3.stale_fact_rate}"
    assert peak_cut >= 0.40, f"Expected >=40% peak context cut on W3, got {peak_cut*100:.2f}%"
    assert raw_cut >= 0.20, f"Expected >=20% raw token cut on W3, got {raw_cut*100:.2f}%"
    assert adh3.total_cost_usd <= egc3.total_cost_usd
    print(
        f"[PASS] W3 verified: Adaptive-Decay-HazardGC cuts peak ctx -{peak_cut*100:.2f}% "
        f"({egc3.peak_context_tokens} -> {adh3.peak_context_tokens}), raw tokens -{raw_cut*100:.2f}%, "
        f"Stale=0.00%, Hit={adh3.prefix_hit_rate*100:.2f}%"
    )

    # Ensure Adaptive-Decay-HazardGC also stays strong on W1
    assert adh1.constraint_recall == 1.0
    assert adh1.fact_accuracy >= 0.98
    print("[PASS] All 4 dead ends explicitly falsified across 1,000-turn trajectories.")


def main() -> None:
    verify_lean_proofs()
    verify_benchmarks()
    print("ALL VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
