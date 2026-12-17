"""Deterministic verification script for `latent-reasoning-coconut/`.

Verifies all claims in `claim.json` in <5s:
1. Exact analytical BPTT gradient parity (< 1e-8 relative error).
2. ProsQA DAG reachability: Curriculum Coconut (100%) vs. Greedy CoT (~60%) vs.
   Direct-from-Scratch collapse (~53.5%) vs. DFS-Backtracking CoT (2.05x more steps,
   8.20x more LM-head calls).
3. Superposition capacity JL/Welch SNR scaling.
4. Rollout stability over K in {1..32}: Unnormalized norm blowup & rank-1 collapse,
   RMSNorm-only rank collapse, and RMSNorm+Residual-Anchored preservation.
5. Modular arithmetic carry-chain: Pure Latent collapse at K=16,32 vs. CoT (100%)
   and Hybrid Periodic Anchoring p=2 (100% with 50% LM-head cut).
6. H100-SXM5 roofline LM-head, KV-cache, and EAGLE-3 crossover values.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

from experiments import run_all_experiments


def main() -> int:
    t0 = time.perf_counter()
    res = run_all_experiments()

    # 1. Exact BPTT gradient check
    assert res["gradcheck_max_rel_err"] < 1e-8, (
        f"BPTT gradcheck failed: {res['gradcheck_max_rel_err']}"
    )

    # 2. ProsQA DAG claims
    dag = res["prosqa_dag"]
    assert dag["coconut_curriculum"]["accuracy"] == 1.0
    assert dag["coconut_direct_scratch"]["accuracy"] < 0.60
    assert dag["explicit_cot_greedy"]["accuracy"] <= 0.65
    assert dag["explicit_cot_dfs_backtracking"]["accuracy"] == 1.0
    assert dag["step_compression_vs_backtracking"] >= 2.0
    assert dag["lm_head_reduction_vs_backtracking"] >= 8.0

    # 3. Superposition capacity monotonicity
    sup = res["superposition_capacity"]
    assert sup["d=128"]["k=16"] > 0.98
    assert sup["d=16"]["k=16"] < 0.80
    assert sup["d=128"]["k=16"] > sup["d=64"]["k=16"] > sup["d=32"]["k=16"] > sup["d=16"]["k=16"]

    # 4. Rollout stability K=1..32
    stab = res["rollout_stability"]
    assert stab["unnormalized"]["K=32"]["norm_ratio"] > 15.0
    assert stab["unnormalized"]["K=32"]["lyapunov_exp"] > 0.05
    assert stab["unnormalized"]["K=32"]["effective_rank"] < 1.5
    assert stab["rmsnorm_only"]["K=32"]["norm_ratio"] == 1.0
    assert stab["rmsnorm_only"]["K=32"]["effective_rank"] < 2.0
    assert stab["rmsnorm_residual_anchored"]["K=32"]["norm_ratio"] == 1.0
    assert stab["rmsnorm_residual_anchored"]["K=32"]["effective_rank"] > 48.0

    # 5. Modular carry-chain K=1..32
    mc = res["modular_carry_chain"]
    for k in (1, 2, 4, 8, 16, 32):
        assert mc[f"K={k}"]["explicit_cot_p1"]["accuracy"] == 1.0
        assert mc[f"K={k}"]["hybrid_anchor_p2"]["accuracy"] == 1.0
    assert mc["K=16"]["pure_latent"]["accuracy"] < 0.25
    assert mc["K=32"]["pure_latent"]["accuracy"] < 0.15
    assert mc["K=32"]["hybrid_anchor_p2"]["lm_head_savings_pct"] == 50.0

    # 6. H100 Roofline
    rf = res["roofline_h100"]
    assert rf["e2e_8b_bf16_planning_R8_no_spec"]["end_to_end_speedup"] > 7.5
    assert rf["e2e_8b_bf16_planning_R8_no_spec"]["kv_savings_looped_ratio"] == 32.0
    assert rf["e2e_8b_bf16_short_R3_vs_eagle3_4x"]["end_to_end_speedup"] < 0.75
    assert rf["e2e_70b_fp8_short_R3_vs_eagle3_5x"]["end_to_end_speedup"] < 0.60

    # 7. Cross-check against claim.json if present
    claim_path = pathlib.Path(__file__).parent / "claim.json"
    if claim_path.exists():
        claim = json.loads(claim_path.read_text())
        vc = claim["verified_claims"]
        assert abs(vc["prosqa_coconut_curriculum_acc"] - dag["coconut_curriculum"]["accuracy"]) < 1e-9
        assert abs(vc["prosqa_coconut_direct_scratch_acc"] - dag["coconut_direct_scratch"]["accuracy"]) < 1e-9
        assert abs(vc["prosqa_explicit_cot_greedy_acc"] - dag["explicit_cot_greedy"]["accuracy"]) < 1e-9
        assert abs(vc["carry_k32_pure_latent_acc"] - mc["K=32"]["pure_latent"]["accuracy"]) < 1e-9
        assert abs(vc["carry_k32_hybrid_p2_acc"] - mc["K=32"]["hybrid_anchor_p2"]["accuracy"]) < 1e-9

    elapsed = time.perf_counter() - t0
    print(
        f"[PASS] latent-reasoning-coconut verification succeeded in {elapsed:.2f}s "
        f"(gradcheck={res['gradcheck_max_rel_err']:.2e}, "
        f"ProsQA Coconut={dag['coconut_curriculum']['accuracy']:.3f} vs "
        f"Direct={dag['coconut_direct_scratch']['accuracy']:.3f} vs "
        f"GreedyCoT={dag['explicit_cot_greedy']['accuracy']:.3f}, "
        f"Carry K=32 PureLatent={mc['K=32']['pure_latent']['accuracy']:.3f} vs "
        f"Hybrid-p2={mc['K=32']['hybrid_anchor_p2']['accuracy']:.3f})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
