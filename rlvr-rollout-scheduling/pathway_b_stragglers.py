"""Pathway B: Straggler Mitigation Lab — EAGLE-3 Speculative Rollout Decoding vs.
Dynamic Mid-Rollout Straggler Migration / Elastic TP vs. Dynamic Length-Budgeting
vs. Static Pool Resizing.
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import heapq
import math
import numpy as np

from hardware_models import (
    GPU_CATALOG,
    GPUSpec,
    MODEL_70B_BF16,
    MODEL_70B_FP8_ROLLOUT,
    ModelSpec,
    decode_step_time_sec,
    grpo_train_step_time_sec,
    max_kv_tokens_per_replica,
    prefill_time_sec,
    sample_cot_lengths,
    weight_sync_time_sec,
)
from pathway_a_cluster_sim import (
    ClusterConfig,
    ReplicaTraj,
    run_colocated_verl,
    run_streaming_disaggregated,
    simulate_rollout_batch_discrete_event,
)


def eagle3_effective_speedup(
    gpu: GPUSpec,
    active_batch: int,
    mean_seq_len: float,
    tp_size: int = 4,
    model: ModelSpec = MODEL_70B_FP8_ROLLOUT,
    tree_width: int = 8,
    draft_depth: int = 4,
    base_accept_len: float = 3.5,
    policy_kl_drift: float = 0.0,
    tail_only_threshold: int | None = None,
) -> float:
    """Physics-grounded EAGLE-3 speedup multiplier over standard AR decode.

    Models:
    1. Memory-BW vs Compute roofline transition as active_batch * tree_width grows.
    2. Draft-head latency overhead (single-layer autoregressive draft decoder x depth).
    3. RL policy drift decay: acceptance length decays exponentially with KL(pi_t || pi_draft).
    4. Optional adaptive gating: disable EAGLE-3 when active_batch > tail_only_threshold.
    """
    if tail_only_threshold is not None and active_batch > tail_only_threshold:
        return 1.0

    # Expected accepted tokens per verification step (1 target + accepted draft tokens)
    # Decays toward 1.35 as RL policy diverges from the frozen EAGLE-3 draft head
    extra_toks = max(0.35, (base_accept_len - 1.0) * math.exp(-3.2 * policy_kl_drift))
    accepted_toks = 1.0 + extra_toks

    t_base = decode_step_time_sec(
        gpu, active_batch, mean_seq_len, tp_size, model, spec_tree_width=1, use_fp8_compute=True
    )
    t_verify = decode_step_time_sec(
        gpu, active_batch, mean_seq_len, tp_size, model, spec_tree_width=tree_width, use_fp8_compute=True
    )
    # EAGLE-3 single-layer draft head overhead (~0.45 ms per draft step + tree attn mask)
    t_draft = draft_depth * (0.00045 + 0.000012 * active_batch)
    t_spec_per_tok = (t_verify + t_draft) / accepted_toks

    return t_base / max(t_spec_per_tok, 1e-9)


def simulate_elastic_tp_migration_batch(
    lengths: np.ndarray,
    n_replicas_tp4: int,
    gpu: GPUSpec,
    model: ModelSpec = MODEL_70B_FP8_ROLLOUT,
    prompt_len: int = 512,
    chunk_tokens: int = 512,
    enable_elastic_tp8: bool = True,
    enable_rebalance: bool = True,
) -> Dict[str, float]:
    """Simulate synchronous rollout batch with dynamic straggler migration & elastic TP4->TP8.

    - Rebalance migration: if replica r1 has >=2 active sequences and another replica r2 is idle,
      migrate one sequence's KV cache over IB/NVLink to r2.
    - Elastic TP8 expansion: once >=50% of replicas are idle and a replica holds a lone straggler
      with >4096 tokens remaining, pair it with an idle replica to decode at TP=8 (halving
      per-GPU weight & KV read traffic), charging KV-cache RDMA transfer latency.
    """
    flat_lens = lengths.reshape(-1)
    n_trajs = len(flat_lens)
    g_size = lengths.shape[1]
    kv_cap = max_kv_tokens_per_replica(gpu, model, tp_size=4)
    fair_cap = max(1, min(64, math.ceil(n_trajs / max(n_replicas_tp4, 1))))

    active: List[List[ReplicaTraj]] = [[] for _ in range(n_replicas_tp4)]
    rep_tp = [4] * n_replicas_tp4
    rep_time = [0.0] * n_replicas_tp4
    rep_busy = [0.0] * n_replicas_tp4
    rep_donated = [False] * n_replicas_tp4  # True if this idle replica merged into a TP8 peer

    next_idx = 0

    def admit_one(r: int) -> bool:
        nonlocal next_idx
        if next_idx >= n_trajs:
            return False
        act = active[r]
        if len(act) >= fair_cap:
            return False
        used = sum(t.prompt_len + t.generated for t in act)
        if act and (used + prompt_len + 2048 > kv_cap):
            return False
        act.append(
            ReplicaTraj(
                prompt_id=next_idx // g_size,
                traj_id=next_idx,
                target_len=int(flat_lens[next_idx]),
                prompt_len=prompt_len,
            )
        )
        next_idx += 1
        return True

    init_pre = [0] * n_replicas_tp4
    progress = True
    while progress and next_idx < n_trajs:
        progress = False
        for r in range(n_replicas_tp4):
            if admit_one(r):
                init_pre[r] += prompt_len
                progress = True

    heap: List[Tuple[float, int]] = []
    for r in range(n_replicas_tp4):
        if init_pre[r] > 0:
            dt = prefill_time_sec(gpu, init_pre[r], prompt_len, 4, model, use_fp8_compute=True)
            rep_time[r] += dt
            rep_busy[r] += dt
        if active[r]:
            heapq.heappush(heap, (rep_time[r], r))

    migrations = 0
    tp8_upgrades = 0
    migration_overhead_s = 0.0

    while heap:
        cur_t, r = heapq.heappop(heap)
        act = active[r]
        if not act:
            continue

        # Check for idle replicas available at cur_t (finished their work)
        if next_idx >= n_trajs:
            idle_reps = [
                ir for ir in range(n_replicas_tp4)
                if not active[ir] and not rep_donated[ir] and rep_time[ir] <= cur_t + 1.0
            ]
            # 1. Rebalance migration if this replica has >= 2 sequences and an idle replica exists
            if enable_rebalance and len(act) >= 2 and idle_reps:
                target_r = idle_reps.pop(0)
                # Migrate the sequence with largest remaining tokens (heuristic: longest generated so far)
                act.sort(key=lambda x: x.generated, reverse=True)
                migrated = act.pop(0)
                kv_bytes = (migrated.prompt_len + migrated.generated) * model.kv_bytes_per_token
                t_mig = kv_bytes / (gpu.ib_bw_gb_s * 4.0 * 0.7 * 1e9) + 0.025
                rep_time[target_r] = max(cur_t, rep_time[target_r]) + t_mig
                rep_busy[target_r] += t_mig
                active[target_r].append(migrated)
                heapq.heappush(heap, (rep_time[target_r], target_r))
                migrations += 1
                migration_overhead_s += t_mig

            # 2. Elastic TP4 -> TP8 upgrade if lone straggler with significant remaining decode
            if (
                enable_elastic_tp8
                and rep_tp[r] == 4
                and len(act) == 1
                and len(idle_reps) >= 1
                and (act[0].target_len - act[0].generated) > 4096
            ):
                donor = idle_reps.pop(0)
                rep_donated[donor] = True
                rep_tp[r] = 8
                # Transfer half the KV shards + reshard TP4->TP8
                kv_bytes = (act[0].prompt_len + act[0].generated) * model.kv_bytes_per_token * 0.5
                t_mig = kv_bytes / (gpu.ib_bw_gb_s * 4.0 * 0.7 * 1e9) + 0.12
                rep_time[r] += t_mig
                rep_busy[r] += t_mig
                tp8_upgrades += 1
                migration_overhead_s += t_mig

        min_rem = min(t.target_len - t.generated for t in act)
        step_toks = min_rem if min_rem < chunk_tokens else chunk_tokens
        b_act = len(act)
        mean_len = sum(t.prompt_len + t.generated for t in act) / b_act + 0.5 * step_toks

        dt_tok = decode_step_time_sec(
            gpu, b_act, mean_len, rep_tp[r], model, use_fp8_compute=True
        )
        dt = step_toks * dt_tok
        rep_time[r] += dt
        rep_busy[r] += dt

        active[r] = [t for t in act if (setattr(t, "generated", t.generated + step_toks) or True) and t.generated < t.target_len]

        added = 0
        while admit_one(r):
            added += 1
        if added > 0:
            dt_pre = prefill_time_sec(gpu, added * prompt_len, prompt_len, rep_tp[r], model, use_fp8_compute=True)
            rep_time[r] += dt_pre
            rep_busy[r] += dt_pre

        if active[r]:
            heapq.heappush(heap, (rep_time[r], r))

    wall_s = max(rep_time)
    mean_busy_s = sum(rep_busy) / n_replicas_tp4
    return {
        "rollout_wall_s": wall_s,
        "idle_bubble_frac": max(0.0, 1.0 - mean_busy_s / max(wall_s, 1e-9)),
        "migrations": migrations,
        "tp8_upgrades": tp8_upgrades,
        "migration_overhead_s": migration_overhead_s,
    }


def run_pathway_b_experiments() -> Dict[str, object]:
    """Run Pathway B straggler mitigation comparison on 128x H100 (70B, G=8, Pareto alpha=1.65)."""
    cfg = ClusterConfig(
        n_gpus=128, gpu_name="H100", prompts_per_step=64, group_size=8, n_steps=12, pareto_alpha=1.65, seed=101
    )
    gpu = GPU_CATALOG[cfg.gpu_name]
    n_replicas = cfg.n_gpus // cfg.tp_rollout
    sync_s = weight_sync_time_sec("verl_colocated", cfg.n_gpus, gpu, gpu, cfg.train_model)

    # Pre-sample identical length batches so all straggler mitigations are compared on exact same traces
    rng = np.random.default_rng(cfg.seed)
    batches = [
        sample_cot_lengths(
            rng, cfg.prompts_per_step, cfg.group_size, dist=cfg.dist, max_len=cfg.max_cot_len,
            pareto_alpha=cfg.pareto_alpha, pareto_scale=cfg.pareto_scale, prompt_corr=cfg.prompt_corr,
        )
        for _ in range(cfg.n_steps)
    ]

    # 1. Batch-size saturation curve for EAGLE-3 (verify compute-bound cliff)
    eagle_batch_curve = []
    for b in [1, 2, 4, 8, 16, 32, 48, 64, 96]:
        sp_fresh = eagle3_effective_speedup(gpu, b, mean_seq_len=8192, policy_kl_drift=0.0)
        sp_drift = eagle3_effective_speedup(gpu, b, mean_seq_len=8192, policy_kl_drift=0.25)
        eagle_batch_curve.append({
            "active_batch": b,
            "speedup_fresh": sp_fresh,
            "speedup_kl_0.25": sp_drift,
        })

    def eval_colocated_variant(name: str, rollout_fn, extra_step_overhead_s: float = 0.0, length_cap: int | None = None):
        step_times, roll_times, bubbles, trunc_fracs = [], [], [], []
        for lens in batches:
            if length_cap is not None:
                eff_lens = np.minimum(lens, length_cap)
                trunc_fracs.append(float(np.mean(lens > length_cap)))
            else:
                eff_lens = lens
                trunc_fracs.append(0.0)
            r_res = rollout_fn(eff_lens)
            t_train = grpo_train_step_time_sec(
                gpu, cfg.n_gpus, eff_lens.reshape(-1) + cfg.prompt_len, cfg.train_model
            )
            t_step = r_res["rollout_wall_s"] + sync_s + t_train + extra_step_overhead_s
            step_times.append(t_step)
            roll_times.append(r_res["rollout_wall_s"])
            bubbles.append(r_res["idle_bubble_frac"])

        return {
            "method": name,
            "mean_step_s": float(np.mean(step_times)),
            "mean_rollout_s": float(np.mean(roll_times)),
            "rollout_bubble_pct": 100.0 * float(np.mean(bubbles)),
            "truncated_traj_pct": 100.0 * float(np.mean(trunc_fracs)),
        }

    # Baseline veRL (128 GPUs)
    base = eval_colocated_variant(
        "Baseline veRL (128 GPUs)",
        lambda L: simulate_rollout_batch_discrete_event(L, n_replicas, gpu, cfg.rollout_model, 4, cfg.prompt_len),
    )

    # Static Pool Resizing: +50% more GPUs (192 GPUs colocated)
    cfg_192 = ClusterConfig(
        n_gpus=192, gpu_name="H100", prompts_per_step=64, group_size=8, n_steps=12, pareto_alpha=1.65, seed=101
    )
    sync_192 = weight_sync_time_sec("verl_colocated", 192, gpu, gpu, cfg.train_model)
    step_192, roll_192, bub_192 = [], [], []
    for lens in batches:
        r_res = simulate_rollout_batch_discrete_event(lens, 192 // 4, gpu, cfg.rollout_model, 4, cfg.prompt_len)
        t_tr = grpo_train_step_time_sec(gpu, 192, lens.reshape(-1) + cfg.prompt_len, cfg.train_model)
        step_192.append(r_res["rollout_wall_s"] + sync_192 + t_tr)
        roll_192.append(r_res["rollout_wall_s"])
        bub_192.append(r_res["idle_bubble_frac"])
    pool_resize_192 = {
        "method": "Static Pool Resize (+50% GPUs -> 192)",
        "mean_step_s": float(np.mean(step_192)),
        "mean_rollout_s": float(np.mean(roll_192)),
        "rollout_bubble_pct": 100.0 * float(np.mean(bub_192)),
        "truncated_traj_pct": 0.0,
        "cost_multiplier": 1.50,
    }

    # EAGLE-3 variants (amortized online head distillation = ~1.5s/step when kept fresh)
    eagle_always_fresh = eval_colocated_variant(
        "EAGLE-3 Always-On (Fresh, KL=0.02)",
        lambda L: simulate_rollout_batch_discrete_event(
            L, n_replicas, gpu, cfg.rollout_model, 4, cfg.prompt_len,
            decode_speedup_fn=lambda b, ml: eagle3_effective_speedup(gpu, b, ml, policy_kl_drift=0.02),
        ),
        extra_step_overhead_s=1.8,
    )
    eagle_tail_only_fresh = eval_colocated_variant(
        "EAGLE-3 Adaptive Tail-Only (B<=8, Fresh)",
        lambda L: simulate_rollout_batch_discrete_event(
            L, n_replicas, gpu, cfg.rollout_model, 4, cfg.prompt_len,
            decode_speedup_fn=lambda b, ml: eagle3_effective_speedup(
                gpu, b, ml, policy_kl_drift=0.02, tail_only_threshold=8
            ),
        ),
        extra_step_overhead_s=1.8,
    )
    eagle_tail_drifted = eval_colocated_variant(
        "EAGLE-3 Tail-Only (Stale Draft, KL=0.30)",
        lambda L: simulate_rollout_batch_discrete_event(
            L, n_replicas, gpu, cfg.rollout_model, 4, cfg.prompt_len,
            decode_speedup_fn=lambda b, ml: eagle3_effective_speedup(
                gpu, b, ml, policy_kl_drift=0.30, tail_only_threshold=8
            ),
        ),
        extra_step_overhead_s=0.0,
    )

    # Dynamic Straggler Migration (Rebalance only vs Rebalance + Elastic TP4->TP8)
    mig_rebal = eval_colocated_variant(
        "Dynamic Migration (Rebalance Only)",
        lambda L: simulate_elastic_tp_migration_batch(
            L, n_replicas, gpu, cfg.rollout_model, cfg.prompt_len, enable_elastic_tp8=False, enable_rebalance=True
        ),
    )
    mig_tp8 = eval_colocated_variant(
        "Dynamic Migration + Elastic TP4->TP8",
        lambda L: simulate_elastic_tp_migration_batch(
            L, n_replicas, gpu, cfg.rollout_model, cfg.prompt_len, enable_elastic_tp8=True, enable_rebalance=True
        ),
    )

    # Dynamic Length-Budgeting (hard caps at 32K, 16K, and adaptive P95 cap)
    cap_32k = eval_colocated_variant(
        "Length-Budget Cap (32K, Approx.)",
        lambda L: simulate_rollout_batch_discrete_event(L, n_replicas, gpu, cfg.rollout_model, 4, cfg.prompt_len),
        length_cap=32768,
    )
    cap_16k = eval_colocated_variant(
        "Length-Budget Cap (16K, Approx.)",
        lambda L: simulate_rollout_batch_discrete_event(L, n_replicas, gpu, cfg.rollout_model, 4, cfg.prompt_len),
        length_cap=16384,
    )

    # StreamRL (tau=2) + Adaptive Tail-Only EAGLE-3 synergy!
    stream_base = run_streaming_disaggregated(cfg, rollout_gpu_frac=0.8125, tau_max=2)
    stream_eagle = run_streaming_disaggregated(
        cfg, rollout_gpu_frac=0.8125, tau_max=2,
        decode_speedup_fn=lambda b, ml: eagle3_effective_speedup(
            gpu, b, ml, policy_kl_drift=0.02, tail_only_threshold=12
        ),
    )

    methods = [
        base,
        pool_resize_192,
        mig_rebal,
        mig_tp8,
        eagle_tail_drifted,
        eagle_always_fresh,
        eagle_tail_only_fresh,
        cap_32k,
        cap_16k,
    ]
    for m in methods:
        m["speedup_vs_base"] = base["mean_step_s"] / m["mean_step_s"]
        cost_mult = m.get("cost_multiplier", 1.0)
        m["cost_efficiency_vs_base"] = m["speedup_vs_base"] / cost_mult

    return {
        "methods_colocated": methods,
        "eagle_batch_saturation": eagle_batch_curve,
        "stream_synergy": {
            "stream_base_s": stream_base["mean_step_s"],
            "stream_plus_eagle_s": stream_eagle["mean_step_s"],
            "synergy_speedup_over_stream": stream_base["mean_step_s"] / stream_eagle["mean_step_s"],
            "total_speedup_vs_verl": base["mean_step_s"] / stream_eagle["mean_step_s"],
        },
    }


if __name__ == "__main__":
    res = run_pathway_b_experiments()
    print("=== Pathway B: Straggler Mitigation on 128x H100 (70B, G=8, Pareto alpha=1.65) ===")
    for m in res["methods_colocated"]:
        print(
            f"{m['method']:42s} | step={m['mean_step_s']:6.1f}s | {m['speedup_vs_base']:.2f}x "
            f"| cost_eff={m['cost_efficiency_vs_base']:.2f}x | bubble={m['rollout_bubble_pct']:4.1f}% "
            f"| trunc={m['truncated_traj_pct']:4.1f}%"
        )
    s = res["stream_synergy"]
    print(
        f"\nStreamRL + EAGLE-3 Synergy: {s['stream_base_s']:.1f}s -> {s['stream_plus_eagle_s']:.1f}s "
        f"({s['synergy_speedup_over_stream']:.2f}x over StreamRL, {s['total_speedup_vs_verl']:.2f}x over veRL)"
    )
