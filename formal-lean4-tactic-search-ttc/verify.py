"""Self-contained Verification Contract for `formal-lean4-tactic-search-ttc`.

Runs deterministic checks (zero fragile wall-clock assertions):
1. Pure Lean 4.36.0 core proof check (`proofs.lean`: 0 sorry, 0 custom axioms, exits 0).
2. Exactness parity gate: `Subgoal-LogConcave-Allocator` vs brute-force enumeration (0.00e+00 gap).
3. Premise-selection retrieval ablation: Hybrid-RRF+TypeFilter beats both Dense and Sparse by >= 15 pp.
4. Novel Algorithm 1 (`AsyncProof-PUCT-RAG`) & Novel Algorithm 2 (`Subgoal-LogConcave-Allocator`)
   dominance over strong baseline (`Sync-Batched-BestFirst-Dense`) on Pass@Budget and Pass/GPU-sec.
5. Explicit falsification of all 4 concrete dead ends:
   - Dead End 1: Synchronous 1-tactic round-trip starves GPU utilization < 15% (13.33%).
   - Dead End 2: Flat Best-of-N whole-proof sampling fails exponentially (p^d) on Competition d=14.
   - Dead End 3: No transposition deduplication causes state explosion & 0% Competition Pass@Budget.
   - Dead End 4: Uncalibrated c_puct (0.01 greedy trap lock-in & 50.0 uniform BFS starvation) -> 0%.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from benchmarks import run_full_benchmark


def verify_lean_proofs() -> None:
    """Verify proofs.lean compiles cleanly with pure Lean 4 core (0 sorry, 0 custom axioms)."""
    lean_path = os.path.join(LAB_DIR, "proofs.lean")
    assert os.path.isfile(lean_path), f"Missing {lean_path}"

    with open(lean_path, "r", encoding="utf-8") as f:
        text = f.read()

    # Check zero sorry, zero axiom declarations, zero Mathlib imports
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("--") or stripped.startswith("/-") or stripped.startswith("-/"):
            continue
        assert "sorry" not in stripped.split(), f"Found sorry in proofs.lean: {stripped}"
        assert not stripped.startswith("axiom "), f"Found custom axiom in proofs.lean: {stripped}"
        assert not stripped.startswith("import Mathlib"), f"Found Mathlib import: {stripped}"

    lean_bin = "/usr/bin/lean" if os.path.isfile("/usr/bin/lean") else shutil.which("lean")
    assert lean_bin is not None, "lean executable not found on PATH or /usr/bin/lean"
    proc = subprocess.run(
        [lean_bin, lean_path],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    print(f"[PASS] Lean 4 core proofs verified ({lean_bin} proofs.lean -> exit 0, 0 sorry, 0 axioms)")


def main() -> int:
    verify_lean_proofs()

    res = run_full_benchmark(n_trials=24, budget_wall_s=1.8, base_seed=20261218)

    # 1. Premise-selection RAG lift
    rag = res["premise_retrieval"]
    r_sparse = rag["sparse_bm25"]["recall_at_k"]
    r_dense = rag["dense_biencoder"]["recall_at_k"]
    r_hybrid = rag["hybrid_rrf_typefilter"]["recall_at_k"]
    assert r_hybrid >= r_sparse + 0.15, f"Hybrid ({r_hybrid}) did not beat Sparse ({r_sparse}) by >=15pp"
    assert r_hybrid >= r_dense + 0.15, f"Hybrid ({r_hybrid}) did not beat Dense ({r_dense}) by >=15pp"
    print(
        f"[PASS] Premise-Selection Recall@16 (120K-scale): "
        f"Dense={r_dense:.3f}, Sparse={r_sparse:.3f}, Hybrid-RRF+TypeFilter={r_hybrid:.3f}"
    )

    # 2. Subgoal-LogConcave-Allocator exactness parity vs brute force
    sp = res["subgoal_allocator_parity"]
    assert sp["optimality_gap"] <= 1e-15, f"Non-zero optimality gap: {sp['optimality_gap']}"
    assert sp["greedy_alloc"] == sp["bruteforce_alloc"], (
        f"Alloc mismatch: {sp['greedy_alloc']} vs {sp['bruteforce_alloc']}"
    )
    assert sp["greedy_vs_uniform_delta"] > 0.03, (
        f"Expected >3pp gain over uniform, got {sp['greedy_vs_uniform_delta']}"
    )
    print(
        f"[PASS] Subgoal-LogConcave-Allocator exactness: gap={sp['optimality_gap']:.2e}, "
        f"alloc={sp['greedy_alloc']}, +{sp['greedy_vs_uniform_delta']*100:.2f}pp vs uniform"
    )

    # 3. Hardware pipeline utilization bounds
    pa = res["pipeline_analysis"]
    assert pa["sync_1tactic_gpu_util"] < 0.15, (
        f"Sync 1-tactic GPU util expected <15%, got {pa['sync_1tactic_gpu_util']:.4f}"
    )
    assert pa["async_b32_w128_gpu_util"] >= 0.99, (
        f"Async B=32 W=128 GPU util expected >=99%, got {pa['async_b32_w128_gpu_util']:.4f}"
    )
    assert pa["required_workers_b32"] == 119, f"Expected W*=119, got {pa['required_workers_b32']}"
    print(
        f"[PASS] Pipeline Roofline: Sync-1Tactic U_gpu={pa['sync_1tactic_gpu_util']*100:.2f}% (<15%) "
        f"vs Async(B=32, W=128) U_gpu={pa['async_b32_w128_gpu_util']*100:.1f}% (W*={pa['required_workers_b32']})"
    )

    # 4. Novel Algorithm 1 & 2 dominance over strong baseline
    ps = res["portfolio_summary"]
    alg12 = ps["async_puct_rag_subgoal"]
    alg1 = ps["async_puct_rag_monolithic"]
    base = ps["strong_baseline_sync_batched_dense"]
    assert alg12["weighted_pass_rate"] >= 0.95, f"Alg 1+2 pass rate too low: {alg12}"
    assert alg1["weighted_pass_rate"] >= 0.95, f"Alg 1 pass rate too low: {alg1}"
    speedup_vs_base = alg12["pass_per_gpu_second"] / base["pass_per_gpu_second"]
    assert speedup_vs_base >= 8.0, f"Expected >=8x Pass/GPU-s vs strong baseline, got {speedup_vs_base:.2f}x"
    print(
        f"[PASS] Portfolio Pass@Budget: Alg1+2={alg12['weighted_pass_rate']*100:.1f}% "
        f"({alg12['pass_per_gpu_second']:.3f} Pass/GPU-s, {speedup_vs_base:.2f}x vs Strong Baseline "
        f"{base['weighted_pass_rate']*100:.1f}% / {base['pass_per_gpu_second']:.3f} Pass/GPU-s)"
    )

    # 5. All 4 Dead Ends explicitly falsified
    tr = res["tier_results"]
    comp = tr["competition"]

    # Dead End 1: Sync 1-tactic GPU starvation
    de1 = comp["dead_end_1_sync_1tactic"]
    assert de1["mean_gpu_util"] < 0.15 and de1["pass_rate"] == 0.0
    print(
        f"[PASS] Dead End 1 Falsified (Sync-1Tactic): Competition Pass={de1['pass_rate']*100:.1f}%, "
        f"U_gpu={de1['mean_gpu_util']*100:.2f}% (<15%)"
    )

    # Dead End 2: Flat Whole-Proof Best-of-N exponential failure on d=14
    de2 = comp["dead_end_2_flat_best_of_n"]
    assert de2["pass_rate"] <= 0.15 and de2["analytical_pass_at_128"] < 0.08
    print(
        f"[PASS] Dead End 2 Falsified (Flat Best-of-N, d=14): Pass@Budget={de2['pass_rate']*100:.2f}%, "
        f"Analytical Pass@128={de2['analytical_pass_at_128']*100:.2f}% (p^14={de2['single_sample_prob_p_pow_d']:.2e})"
    )

    # Dead End 3: No Transposition Deduplication
    de3 = comp["dead_end_3_no_transposition"]
    comp_alg1 = comp["async_puct_rag_monolithic"]
    comp_alg12 = comp["async_puct_rag_subgoal"]
    state_blowup = de3["mean_unique_states"] / comp_alg1["mean_unique_states"]
    assert de3["pass_rate"] == 0.0 and state_blowup >= 2.0
    assert comp_alg12["mean_unique_states"] < comp_alg1["mean_unique_states"]
    print(
        f"[PASS] Dead End 3 Falsified (No Transposition): Competition Pass={de3['pass_rate']*100:.1f}%, "
        f"States={de3['mean_unique_states']:.1f} ({state_blowup:.2f}x vs {comp_alg1['mean_unique_states']:.1f} dedup, "
        f"{de3['mean_unique_states']/comp_alg12['mean_unique_states']:.2f}x vs {comp_alg12['mean_unique_states']:.1f} subgoal)"
    )

    # Dead End 4: Uncalibrated c_puct (both c -> 0 and c -> inf fail on Competition)
    sw = res["cpuct_sweep_competition"]
    assert sw["0.01"] == 0.0 and sw["1.5"] == 1.0 and sw["50.0"] == 0.0
    print(
        f"[PASS] Dead End 4 Falsified (Uncalibrated c_puct on Competition): "
        f"c=0.01->{sw['0.01']*100:.0f}%, c=1.5->{sw['1.5']*100:.0f}%, c=50.0->{sw['50.0']*100:.0f}%"
    )

    print("ALL VERIFICATION GATES PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
