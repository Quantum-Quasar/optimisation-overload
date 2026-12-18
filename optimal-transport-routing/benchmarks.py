"""
Deterministic Benchmark Suite for `optimal-transport-routing/`.

Executes 5 comprehensive stress benchmarks (fixed seed=42):
  1. Static Zipfian Skew & Routing Quality vs Load Imbalance Pareto
  2. Sudden Domain Shift (Code -> Math -> Multilingual) Transient Recovery
  3. Autoregressive Causal Leakage & Single-Token Decode (B=1) Collapse
  4. Small-Epsilon Numerical Underflow (Linear vs Log-Domain vs EA-LogSinkhorn)
  5. Distributed Sinkhorn All-Reduce Roofline (H100 & B200, EP in {8, 32, 64})

Writes reproducible results to `optimal-transport-routing/results.json`.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List
import numpy as np

from routers import (
    AuxLossFreeRouter,
    DMSinkhornRouter,
    EntropyAdaptiveSinkhornRouter,
    ExpertChoiceRouter,
    LinearSinkhornRouter,
    LogSinkhornRouter,
    TopKAuxLossRouter,
    generate_zipf_logits,
    log_sinkhorn_solve,
)
from distributed_roofline import (
    B200_SXM,
    H100_SXM5,
    MoELayerConfig,
    max_beneficial_sinkhorn_iters,
    moe_layer_latency_us,
    sinkhorn_allreduce_latency_us,
)


def run_benchmark_1_zipf_pareto(E: int = 64, k: int = 4, B: int = 512, n_steps: int = 30) -> Dict[str, Any]:
    """
    Benchmark 1: Severe Zipfian skew (s=1.2) steady-state Pareto frontier
    comparing routing quality (affinity retention, top-1 purity), load imbalance,
    gradient conflict, token drop rate, and router iteration count.
    """
    rng = np.random.default_rng(42)
    batches = [
        generate_zipf_logits(rng, B=B, E=E, zipf_s=1.2, logit_scale=2.0, hot_offset=0, domain_bias_strength=1.6)
        for _ in range(n_steps)
    ]

    methods: List[Dict[str, Any]] = []

    # 1. Top-k + Switch Aux Loss (alpha in {0.0, 0.01, 0.1, 1.0})
    for alpha in [0.0, 0.01, 0.1, 1.0]:
        router = TopKAuxLossRouter(E=E, k=k, alpha=alpha, lr=0.6)
        res_list = [router.route(b, update_state=True) for b in batches]
        tail = res_list[-10:]
        methods.append({
            "name": f"Top-k + AuxLoss (alpha={alpha})" if alpha > 0 else "Unconstrained Top-k (alpha=0)",
            "imbalance": round(float(np.mean([r.imbalance for r in tail])), 4),
            "cv": round(float(np.mean([r.cv for r in tail])), 4),
            "affinity_retention": round(float(np.mean([r.affinity_retention for r in tail])), 4),
            "top1_purity": round(float(np.mean([r.top1_purity for r in tail])), 4),
            "token_drop_rate": round(float(np.mean([r.token_drop_rate for r in tail])), 4),
            "grad_cosine_conflict": round(float(np.mean([r.grad_cosine_conflict for r in tail])), 4),
            "iters": 0,
        })

    # 2. Aux-Loss-Free Dynamic Bias (gamma in {0.02, 0.1, 0.5, 1.0})
    for gamma in [0.02, 0.1, 0.5, 1.0]:
        router = AuxLossFreeRouter(E=E, k=k, gamma=gamma)
        res_list = [router.route(b, update_state=True) for b in batches]
        tail = res_list[-10:]
        load_swings = [
            float(np.sum(np.abs(tail[i].loads - tail[i - 1].loads)) / (B * k))
            for i in range(1, len(tail))
        ]
        methods.append({
            "name": f"Aux-Loss-Free (gamma={gamma})",
            "imbalance": round(float(np.mean([r.imbalance for r in tail])), 4),
            "cv": round(float(np.mean([r.cv for r in tail])), 4),
            "affinity_retention": round(float(np.mean([r.affinity_retention for r in tail])), 4),
            "top1_purity": round(float(np.mean([r.top1_purity for r in tail])), 4),
            "token_drop_rate": 0.0,
            "grad_cosine_conflict": 0.0,
            "load_swing_l1": round(float(np.mean(load_swings)), 4),
            "iters": 0,
        })

    # 3. Expert-Choice Routing
    ec_router = ExpertChoiceRouter(E=E, k=k, capacity_factor=1.0)
    ec_tail = [ec_router.route(b) for b in batches[-10:]]
    methods.append({
        "name": "Expert-Choice (C=1.0)",
        "imbalance": round(float(np.mean([r.imbalance for r in ec_tail])), 4),
        "cv": round(float(np.mean([r.cv for r in ec_tail])), 4),
        "affinity_retention": round(float(np.mean([r.affinity_retention for r in ec_tail])), 4),
        "top1_purity": round(float(np.mean([r.top1_purity for r in ec_tail])), 4),
        "token_drop_rate": round(float(np.mean([r.token_drop_rate for r in ec_tail])), 4),
        "grad_cosine_conflict": 0.0,
        "iters": 0,
    })

    # 4. Cold Log-Domain Sinkhorn (T in {1, 3, 5, 10, 20}, eps=0.5)
    for T in [1, 3, 5, 10, 20]:
        sk_router = LogSinkhornRouter(E=E, k=k, eps=0.5, n_iters=T)
        sk_tail = [sk_router.route(b) for b in batches[-10:]]
        methods.append({
            "name": f"Cold Log-Sinkhorn (T={T}, eps=0.5)",
            "imbalance": round(float(np.mean([r.imbalance for r in sk_tail])), 4),
            "cv": round(float(np.mean([r.cv for r in sk_tail])), 4),
            "affinity_retention": round(float(np.mean([r.affinity_retention for r in sk_tail])), 4),
            "top1_purity": round(float(np.mean([r.top1_purity for r in sk_tail])), 4),
            "token_drop_rate": 0.0,
            "grad_cosine_conflict": 0.0,
            "marginal_l1_error": round(float(np.mean([r.marginal_l1_error for r in sk_tail])), 5),
            "iters": T,
        })

    # 5. Novel Algorithm 1: DM-Sinkhorn-MoE (T in {1, 2}, eps=0.5)
    for T in [1, 2]:
        dm_router = DMSinkhornRouter(E=E, k=k, eps=0.5, n_iters=T, ema_beta=0.5, momentum=0.35)
        res_list = [dm_router.route(b, update_state=True) for b in batches]
        tail = res_list[-10:]
        methods.append({
            "name": f"DM-Sinkhorn-MoE (Novel, T={T}, eps=0.5)",
            "imbalance": round(float(np.mean([r.imbalance for r in tail])), 4),
            "cv": round(float(np.mean([r.cv for r in tail])), 4),
            "affinity_retention": round(float(np.mean([r.affinity_retention for r in tail])), 4),
            "top1_purity": round(float(np.mean([r.top1_purity for r in tail])), 4),
            "token_drop_rate": 0.0,
            "grad_cosine_conflict": 0.0,
            "marginal_l1_error": round(float(np.mean([r.marginal_l1_error for r in tail])), 5),
            "iters": T,
        })

    # 6. Novel Algorithm 2: Entropy-Adaptive Log-Sinkhorn (T=5, tau=0.25)
    ea_router = EntropyAdaptiveSinkhornRouter(E=E, k=k, tau=0.25, n_iters=5)
    ea_tail = [ea_router.route(b) for b in batches[-10:]]
    methods.append({
        "name": "EA-LogSinkhorn (Novel, T=5, tau=0.25)",
        "imbalance": round(float(np.mean([r.imbalance for r in ea_tail])), 4),
        "cv": round(float(np.mean([r.cv for r in ea_tail])), 4),
        "affinity_retention": round(float(np.mean([r.affinity_retention for r in ea_tail])), 4),
        "top1_purity": round(float(np.mean([r.top1_purity for r in ea_tail])), 4),
        "token_drop_rate": 0.0,
        "grad_cosine_conflict": 0.0,
        "marginal_l1_error": round(float(np.mean([r.marginal_l1_error for r in ea_tail])), 5),
        "eps_used": round(float(np.mean([r.eps_used for r in ea_tail])), 4),
        "iters": 5,
    })

    return {"config": {"E": E, "k": k, "B": B, "zipf_s": 1.2, "n_steps": n_steps}, "methods": methods}


def run_benchmark_2_domain_shift(E: int = 64, k: int = 4, B: int = 512) -> Dict[str, Any]:
    """
    Benchmark 2: Sudden Domain Shift (Code -> Math -> Multilingual).
    Steps 0-19:  Code (hot_offset=0)
    Steps 20-39: Math (hot_offset=20)
    Steps 40-59: Multilingual (hot_offset=40)
    """
    rng = np.random.default_rng(123)
    batches = []
    for step in range(60):
        offset = 0 if step < 20 else (20 if step < 40 else 40)
        batches.append(
            generate_zipf_logits(
                rng, B=B, E=E, zipf_s=1.2, logit_scale=2.0, hot_offset=offset, domain_bias_strength=2.0
            )
        )

    def _eval_trajectory(name: str, imbs: List[float], rets: List[float], iters: int) -> Dict[str, Any]:
        shift1_peak = float(max(imbs[20:25]))
        shift2_peak = float(max(imbs[40:45]))
        rec1 = next((i for i, v in enumerate(imbs[20:40]) if v <= 1.50), 20)
        rec2 = next((i for i, v in enumerate(imbs[40:60]) if v <= 1.50), 20)
        return {
            "name": name,
            "mean_imbalance": round(float(np.mean(imbs)), 4),
            "shift1_peak_imbalance": round(shift1_peak, 4),
            "shift2_peak_imbalance": round(shift2_peak, 4),
            "shift1_recovery_steps": int(rec1),
            "shift2_recovery_steps": int(rec2),
            "mean_affinity_retention": round(float(np.mean(rets)), 4),
            "iters": iters,
        }

    results = []

    r_alf_slow = AuxLossFreeRouter(E=E, k=k, gamma=0.02)
    out = [r_alf_slow.route(b) for b in batches]
    results.append(_eval_trajectory("Aux-Loss-Free (gamma=0.02)", [x.imbalance for x in out], [x.affinity_retention for x in out], 0))

    r_alf_med = AuxLossFreeRouter(E=E, k=k, gamma=0.1)
    out = [r_alf_med.route(b) for b in batches]
    results.append(_eval_trajectory("Aux-Loss-Free (gamma=0.10)", [x.imbalance for x in out], [x.affinity_retention for x in out], 0))

    r_alf_hi = AuxLossFreeRouter(E=E, k=k, gamma=0.8)
    out = [r_alf_hi.route(b) for b in batches]
    results.append(_eval_trajectory("Aux-Loss-Free (gamma=0.80, oscillating)", [x.imbalance for x in out], [x.affinity_retention for x in out], 0))

    r_cold20 = LogSinkhornRouter(E=E, k=k, eps=0.5, n_iters=20)
    out = [r_cold20.route(b) for b in batches]
    results.append(_eval_trajectory("Cold Log-Sinkhorn (T=20)", [x.imbalance for x in out], [x.affinity_retention for x in out], 20))

    r_cold2 = LogSinkhornRouter(E=E, k=k, eps=0.5, n_iters=2)
    out = [r_cold2.route(b) for b in batches]
    results.append(_eval_trajectory("Cold Log-Sinkhorn (T=2)", [x.imbalance for x in out], [x.affinity_retention for x in out], 2))

    r_dm2 = DMSinkhornRouter(E=E, k=k, eps=0.5, n_iters=2, ema_beta=0.5, momentum=0.35)
    out = [r_dm2.route(b) for b in batches]
    results.append(_eval_trajectory("DM-Sinkhorn-MoE (Novel, T=2)", [x.imbalance for x in out], [x.affinity_retention for x in out], 2))

    return {"config": {"E": E, "k": k, "B": B, "shift_steps": [20, 40]}, "methods": results}


def run_benchmark_3_causality_and_decode(E: int = 32, k: int = 2, B_seq: int = 64, decode_steps: int = 512) -> Dict[str, Any]:
    """
    Benchmark 3:
      (a) Autoregressive Causal Leakage Test
      (b) Single-Token Decode (B=1) Stream over 512 autoregressive steps
    """
    rng = np.random.default_rng(777)
    S_base = generate_zipf_logits(rng, B=B_seq, E=E, zipf_s=1.2, logit_scale=2.0, domain_bias_strength=1.6)
    S_pert = S_base.copy()
    S_pert[-8:, :] += rng.normal(0.0, 12.0, size=(8, E))
    prefix_len = B_seq - 8

    def _leakage_rate(idx_a: np.ndarray, idx_b: np.ndarray) -> float:
        changed = 0
        for t in range(prefix_len):
            set_a = set(int(x) for x in idx_a[t] if x >= 0)
            set_b = set(int(x) for x in idx_b[t] if x >= 0)
            if set_a != set_b:
                changed += 1
        return changed / float(prefix_len)

    leakage = {}
    sk = LogSinkhornRouter(E=E, k=k, eps=0.5, n_iters=10)
    leakage["Cold Log-Sinkhorn (T=10, batch)"] = round(_leakage_rate(sk.route(S_base).indices, sk.route(S_pert).indices), 4)

    ec = ExpertChoiceRouter(E=E, k=k, capacity_factor=1.0)
    leakage["Expert-Choice (C=1.0, batch)"] = round(_leakage_rate(ec.route(S_base).indices, ec.route(S_pert).indices), 4)

    alf = AuxLossFreeRouter(E=E, k=k, gamma=0.02)
    leakage["Aux-Loss-Free (causal bias)"] = round(
        _leakage_rate(alf.route(S_base, update_state=False).indices, alf.route(S_pert, update_state=False).indices), 4
    )

    dm = DMSinkhornRouter(E=E, k=k, eps=0.5, n_iters=2)
    # Warm up on 5 prefill batches to converge dual potential
    for _ in range(5):
        S_prefill = generate_zipf_logits(rng, B=256, E=E, zipf_s=1.2, logit_scale=2.0, domain_bias_strength=1.6)
        dm.route(S_prefill, causal_decode=False, update_state=True)
    leakage["DM-Sinkhorn-MoE (causal decode mode)"] = round(
        _leakage_rate(
            dm.route(S_base, causal_decode=True, update_state=False).indices,
            dm.route(S_pert, causal_decode=True, update_state=False).indices,
        ),
        4,
    )

    # Single-Token Decode (B=1) Stream
    S_stream = generate_zipf_logits(rng, B=decode_steps, E=E, zipf_s=1.2, logit_scale=2.0, domain_bias_strength=1.6)

    def _eval_b1_stream(name: str, router_fn) -> Dict[str, Any]:
        loads = np.zeros(E, dtype=np.int64)
        total_slots = 0
        total_iters = 0
        aff_list = []
        for t in range(decode_steps):
            tok = S_stream[t : t + 1, :]
            res = router_fn(tok)
            loads += res.loads
            total_slots += int(res.loads.sum())
            total_iters += res.iters_run
            aff_list.append(res.affinity_retention)
        mean_l = loads.mean()
        imb = float(loads.max() / max(mean_l, 1e-12))
        return {
            "name": name,
            "stream_imbalance": round(imb, 4),
            "stream_affinity_retention": round(float(np.mean(aff_list)), 4),
            "slots_per_token": round(total_slots / float(decode_steps), 2),
            "expected_slots_per_token": k,
            "sinkhorn_iters_per_token": round(total_iters / float(decode_steps), 2),
        }

    sk_b1 = LogSinkhornRouter(E=E, k=k, eps=0.5, n_iters=10)
    ec_b1 = ExpertChoiceRouter(E=E, k=k, capacity_factor=1.0)
    dm_b1 = DMSinkhornRouter(E=E, k=k, eps=0.5, n_iters=2, decode_lr=0.02)
    for _ in range(5):
        S_pre = generate_zipf_logits(rng, B=256, E=E, zipf_s=1.2, logit_scale=2.0, domain_bias_strength=1.6)
        dm_b1.route(S_pre, causal_decode=False, update_state=True)
    topk_b1 = TopKAuxLossRouter(E=E, k=k, alpha=0.0)

    decode_stream = [
        _eval_b1_stream("Unconstrained Top-k (B=1)", lambda x: topk_b1.route(x, update_state=False)),
        _eval_b1_stream("Cold Log-Sinkhorn (B=1, T=10)", lambda x: sk_b1.route(x)),
        _eval_b1_stream("Expert-Choice (B=1, C=1.0)", lambda x: ec_b1.route(x)),
        _eval_b1_stream("DM-Sinkhorn-MoE (B=1, causal decode)", lambda x: dm_b1.route(x, causal_decode=True, update_state=True)),
    ]

    _, _, P_b1, _ = log_sinkhorn_solve(S_stream[0:1, :], eps=0.5, k=k, n_iters=10)
    b1_plan_spread = float(P_b1.max() - P_b1.min())

    return {
        "causal_leakage_rates": leakage,
        "b1_cold_sinkhorn_plan_spread": b1_plan_spread,
        "b1_decode_stream": decode_stream,
    }


def run_benchmark_4_numerical_stability(E: int = 64, k: int = 4, B: int = 256) -> Dict[str, Any]:
    """
    Benchmark 4: Small-Epsilon Numerical Underflow & Scale-Invariance Sweep.
    """
    rng = np.random.default_rng(2026)
    S = generate_zipf_logits(rng, B=B, E=E, zipf_s=1.2, logit_scale=2.5, domain_bias_strength=2.0)

    eps_grid = [1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.001]
    eps_sweep = []
    for eps in eps_grid:
        lin_res = LinearSinkhornRouter(E=E, k=k, eps=eps, n_iters=10, dtype=np.float32).route(S)
        log_res = LogSinkhornRouter(E=E, k=k, eps=eps, n_iters=10).route(S)
        eps_sweep.append({
            "eps": eps,
            "linear_fp32_nan": lin_res.has_nan,
            "linear_fp32_imbalance": None if lin_res.has_nan else round(lin_res.imbalance, 4),
            "log_domain_nan": log_res.has_nan,
            "log_domain_imbalance": round(log_res.imbalance, 4),
            "log_domain_affinity": round(log_res.affinity_retention, 4),
            "log_domain_marg_l1": round(log_res.marginal_l1_error, 5),
        })

    scale_sweep = []
    for scale in [0.05, 0.5, 1.0, 10.0, 50.0]:
        S_scaled = S * scale
        fixed_log = LogSinkhornRouter(E=E, k=k, eps=0.5, n_iters=5).route(S_scaled)
        ea_log = EntropyAdaptiveSinkhornRouter(E=E, k=k, tau=0.25, n_iters=5).route(S_scaled)
        scale_sweep.append({
            "logit_scale": scale,
            "fixed_eps_imbalance": round(fixed_log.imbalance, 4),
            "fixed_eps_affinity": round(fixed_log.affinity_retention, 4),
            "ea_imbalance": round(ea_log.imbalance, 4),
            "ea_affinity": round(ea_log.affinity_retention, 4),
            "ea_eps_used": round(ea_log.eps_used, 4),
        })

    return {
        "logit_range": [round(float(S.min()), 3), round(float(S.max()), 3)],
        "eps_sweep": eps_sweep,
        "scale_sweep": scale_sweep,
    }


def run_benchmark_5_distributed_roofline() -> Dict[str, Any]:
    """
    Benchmark 5: Distributed Sinkhorn All-Reduce Roofline across EP in {8, 32, 64}
    on H100 SXM5 (400G NDR IB) and B200 SXM (800G XDR IB).
    """
    cfg = MoELayerConfig(E=64, k=4, d_model=4096, d_ffn=2048, dtype_bytes=2)
    rows = []

    for hw in [H100_SXM5, B200_SXM]:
        for ep in [8, 32, 64]:
            for b_local in [64, 256, 1024]:
                unbal = moe_layer_latency_us(hw, cfg, ep, b_local, imbalance=3.20, sinkhorn_iters=0)
                cold20 = moe_layer_latency_us(hw, cfg, ep, b_local, imbalance=1.03, sinkhorn_iters=20)
                dm2 = moe_layer_latency_us(hw, cfg, ep, b_local, imbalance=1.05, sinkhorn_iters=2)
                dm1 = moe_layer_latency_us(hw, cfg, ep, b_local, imbalance=1.08, sinkhorn_iters=1)
                t_max = max_beneficial_sinkhorn_iters(hw, cfg, ep, b_local, imbalance_unbalanced=3.20, imbalance_balanced=1.05)

                rows.append({
                    "hardware": hw.name,
                    "ep": ep,
                    "b_local": b_local,
                    "unbalanced_us": unbal["total_us"],
                    "cold20_us": cold20["total_us"],
                    "cold20_sync_us": cold20["sinkhorn_sync_us"],
                    "cold20_sync_share_pct": cold20["sync_share_pct"],
                    "dm2_us": dm2["total_us"],
                    "dm2_sync_us": dm2["sinkhorn_sync_us"],
                    "dm1_us": dm1["total_us"],
                    "dm2_speedup_vs_cold20": round(cold20["total_us"] / dm2["total_us"], 3),
                    "dm2_speedup_vs_unbalanced": round(unbal["total_us"] / dm2["total_us"], 3),
                    "t_max_beneficial_iters": round(t_max, 2),
                })

    sync_table = []
    for hw in [H100_SXM5, B200_SXM]:
        for ep in [8, 32, 64]:
            s20 = sinkhorn_allreduce_latency_us(hw, ep, cfg.E, n_iters=20)
            s2 = sinkhorn_allreduce_latency_us(hw, ep, cfg.E, n_iters=2)
            sync_table.append({
                "hardware": hw.name,
                "ep": ep,
                "per_iter_us": round(s20["per_iter_us"], 2),
                "t20_sync_us": round(s20["total_sync_us"], 2),
                "t2_sync_us": round(s2["total_sync_us"], 2),
                "alpha_fraction": round(s20["alpha_fraction"], 4),
            })

    return {"sync_table": sync_table, "layer_roofline": rows}


def run_all_benchmarks(save_json: bool = True) -> Dict[str, Any]:
    t0 = time.perf_counter()
    results = {
        "benchmark_1_zipf_pareto": run_benchmark_1_zipf_pareto(),
        "benchmark_2_domain_shift": run_benchmark_2_domain_shift(),
        "benchmark_3_causality_and_decode": run_benchmark_3_causality_and_decode(),
        "benchmark_4_numerical_stability": run_benchmark_4_numerical_stability(),
        "benchmark_5_distributed_roofline": run_benchmark_5_distributed_roofline(),
    }
    elapsed = round(time.perf_counter() - t0, 3)
    results["elapsed_sec"] = elapsed

    if save_json:
        out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
    return results


if __name__ == "__main__":
    res = run_all_benchmarks(save_json=True)
    print(f"Benchmarks completed in {res['elapsed_sec']}s\n")

    print("=== BENCHMARK 1: Zipfian Skew Pareto (E=64, k=4, B=512) ===")
    for m in res["benchmark_1_zipf_pareto"]["methods"]:
        swing = f" | swing={m['load_swing_l1']:.3f}" if "load_swing_l1" in m else ""
        print(
            f"  {m['name']:42s} | imb={m['imbalance']:6.3f}x | aff={m['affinity_retention']:6.4f} "
            f"| top1={m['top1_purity']:6.4f} | drop={m['token_drop_rate']:6.4f} | cos={m['grad_cosine_conflict']:+6.3f}{swing}"
        )

    print("\n=== BENCHMARK 2: Sudden Domain Shift (Code -> Math -> Multilingual) ===")
    for m in res["benchmark_2_domain_shift"]["methods"]:
        print(
            f"  {m['name']:42s} | mean_imb={m['mean_imbalance']:6.3f}x | peak1={m['shift1_peak_imbalance']:6.3f}x "
            f"| rec1={m['shift1_recovery_steps']:2d} | peak2={m['shift2_peak_imbalance']:6.3f}x | rec2={m['shift2_recovery_steps']:2d}"
        )

    print("\n=== BENCHMARK 3: Causal Leakage & B=1 Single-Token Decode ===")
    for k_name, v in res["benchmark_3_causality_and_decode"]["causal_leakage_rates"].items():
        print(f"  Leakage | {k_name:42s}: {v*100:6.2f}%")
    print(f"  B=1 Cold Sinkhorn plan spread (max-min): {res['benchmark_3_causality_and_decode']['b1_cold_sinkhorn_plan_spread']:.2e}")
    for m in res["benchmark_3_causality_and_decode"]["b1_decode_stream"]:
        print(
            f"  B=1 Stream | {m['name']:38s} | imb={m['stream_imbalance']:6.3f}x | aff={m['stream_affinity_retention']:6.4f} "
            f"| slots/tok={m['slots_per_token']:5.2f} (exp {m['expected_slots_per_token']}) | iters={m['sinkhorn_iters_per_token']}"
        )

    print("\n=== BENCHMARK 4: Numerical Stability & Scale Invariance ===")
    for row in res["benchmark_4_numerical_stability"]["eps_sweep"]:
        print(
            f"  eps={row['eps']:6.3f} | lin_fp32_nan={str(row['linear_fp32_nan']):5s} "
            f"| log_nan={str(row['log_domain_nan']):5s} | log_imb={row['log_domain_imbalance']:6.3f}x | log_aff={row['log_domain_affinity']:6.4f}"
        )
    print("  -- Scale Invariance (Fixed eps=0.5 vs EA-LogSinkhorn) --")
    for row in res["benchmark_4_numerical_stability"]["scale_sweep"]:
        print(
            f"  scale={row['logit_scale']:5.2f} | fixed_imb={row['fixed_eps_imbalance']:6.3f}x (aff={row['fixed_eps_affinity']:.4f}) "
            f"| EA_imb={row['ea_imbalance']:6.3f}x (aff={row['ea_affinity']:.4f}, eps={row['ea_eps_used']:.3f})"
        )

    print("\n=== BENCHMARK 5: Distributed Sinkhorn All-Reduce Roofline ===")
    for row in res["benchmark_5_distributed_roofline"]["layer_roofline"]:
        if row["b_local"] in (64, 256):
            print(
                f"  {row['hardware']:23s} | EP={row['ep']:2d} | B_loc={row['b_local']:4d} "
                f"| unbal={row['unbalanced_us']:7.1f}us | cold20={row['cold20_us']:7.1f}us (sync={row['cold20_sync_share_pct']:5.1f}%) "
                f"| dm2={row['dm2_us']:6.1f}us | dm2_vs_cold20={row['dm2_speedup_vs_cold20']:5.2f}x | T_max={row['t_max_beneficial_iters']:5.2f}"
            )
