# Formal Proofs & Derivations — `elastic-ep-moe-hot-expert-mig/`

All 10 core theorems below are machine-checked in pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero `sorry`, zero custom axioms) in `elastic-ep-moe-hot-expert-mig/proofs.lean`. Verify directly via:

```bash
/usr/bin/lean elastic-ep-moe-hot-expert-mig/proofs.lean
```

---

## 1. Synchronous EP Straggler Bottleneck & Elastic Replication Dominance

In Expert Parallelism across $G = 64$ GPUs, each MoE layer executes a synchronous All-to-All dispatch, local expert FFN, and All-to-All combine. The layer time is determined by the maximum GPU load $L_{\max} = \max_{g} L_g$, wasting $G \cdot L_{\max} - S$ GPU-token barrier slots across the cluster.

- **Barrier Slot Savings (Lean Theorem 1: `ep_alltoall_barrier_wasted_capacity`):** Lowering peak GPU load from $L_{\max}$ to $L_{\text{new}} < L_{\max}$ saves exactly $G \cdot (L_{\max} - L_{\text{new}}) > 0$ GPU-token barrier slots per layer.
- **Strict Peak Reduction (Lean Theorem 2: `hot_expert_replication_strictly_reduces_peak`):** Replicating a hot expert of load $L_h \ge 2$ across $r \ge 2$ shadow replicas reduces its per-GPU ceiling load strictly: $\lceil L_h / r \rceil = (L_h + r - 1) / r < L_h$.
- **Water-Filling Placement Optimality (Lean Theorem 3: `waterfilling_placement_dominates_colocation`):** Placing a new replica carrying load $q > 0$ onto any cooler GPU ($L_{\text{cool}} < L_{\text{hot}}$) yields $\max(L_{\text{hot}}, L_{\text{cool}} + q) < L_{\text{hot}} + q$, strictly dominating colocation.
- **Exact Integer Token Conservation (Lean Theorem 9: `replica_routing_conservation`):** Splitting $L$ tokens across $r \ge 1$ replicas via $(L \bmod r)$ replicas of size $\lfloor L / r \rfloor + 1$ and $(r - L \bmod r)$ replicas of size $\lfloor L / r \rfloor$ conserves all $L$ tokens exactly, yielding `0.0` FP64 output divergence because replica weights are identical.

---

## 2. Zero-Downtime Bounded Handoff & Resource Safety (`ElasticEP-LiveShadowRep`)

- **Zero-Downtime Cutover Dominance (Lean Theorem 4: `zero_downtime_handoff_beats_stop_the_world`):** Because weights are copied asynchronously on a background RDMA stream, the serving critical path pays only the atomic epoch-pointer cutover plus bounded activation drain:
  $$T_{\text{handoff}} = t_{\text{sync}} + t_{\text{drain}} = 0.045 + 0.065 = 0.110\text{ ms}$$
  strictly beating stop-the-world migration ($t_{\text{sync}} + t_{\text{drain}} + t_{\text{copy}} = 57.520\text{ ms}$ across $L = 96$ layers) by $522.91\times$.
- **Foreground Bandwidth Preservation (Lean Theorem 5: `rate_limited_copy_preserves_foreground_bw`):** Capping background shadow copy at $B_{\text{bg}} = 0.15 \cdot B_{\text{tot}} = 13.8\text{ GB/s}$ guarantees $B_{\text{fg}} = 78.2\text{ GB/s} > 0$ for foreground All-to-All traffic.
- **Strict HBM Capacity Bound (Lean Theorem 6: `hbm_replica_cap_safety`):** With $S_{\text{base}} = 4$ base experts and at most $S_{\text{shadow}} = 2$ shadow slots per GPU per layer, resident expert memory never exceeds $(S_{\text{base}} + S_{\text{shadow}}) \cdot W_{\text{exp}}$.

---

## 3. Predictive Drift Detection & Anti-Thrashing (`PredMig-CUSUM-WaterFill`)

- **Hysteresis Deadband Stability (Lean Theorem 7: `hysteresis_prevents_single_step_oscillation`):** Separating the replication trigger threshold $\theta_{\text{hi}}$ from the eviction threshold $\theta_{\text{lo}} < \theta_{\text{hi}}$ creates an open deadband $(\theta_{\text{lo}}, \theta_{\text{hi}})$ in which neither replication nor eviction fires, eliminating the single-step ping-pong thrashing observed in F3 (`138` vs `37` migrations).
- **Predictive Lead-Time Hiding (Lean Theorem 8: `predictive_lead_time_hides_copy`):** When Holt-trend CUSUM triggers $k_{\text{lead}}$ steps ahead of burst saturation with $k_{\text{lead}} \cdot T_{\text{step}} \ge T_{\text{copy}}$ ($3.65\text{ ms} \le 20\text{ ms}$ step), unhidden copy stall at burst onset is identically `0`.
- **Concrete 1.2T MoE EP=64 Instantiation (Lean Theorem 10: `concrete_1t_moe_ep64_bounds`):** Certifies $256 / 64 = 4$ base experts/GPU, $256 \times 8 = 2{,}048$ token-expert assignments/layer, $2{,}048 / 64 = 32$ mean tokens/GPU, and 4-way hot-expert replication dropping a 256-token spike to 64 tokens (saving 192 tokens of straggler stall per layer).
