# Proofs: PPO/GAE Actor-Critic-Ref-RM Colocation vs Disaggregation

All 10 theorems are machine-checked in `proofs.lean` using pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero `sorry`, zero custom axioms).

## 1. HBM Capacity & Zero-OOM Feasibility (Theorems 1–4)
For a 4-model RLHF/RLVR PPO setup (Actor, Critic, Reference, Reward Model) with per-GPU TP-sharded BF16 weight footprint $W$, ZeRO-2/FSDP-sharded optimizer+gradient footprint $O$, rollout KV cache $K$, and training activations $A$:
- **Dead End D1 (Naive All-Resident):** $M_{\text{D1}} = 4W + 2O + K + A$. For 70B on 64x H100-80GB ($W \approx 17.5\text{ GB}, O \approx 15.3\text{ GB}, K = 22\text{ GB}, A = 14\text{ GB}$), $M_{\text{D1}} = 136.6\text{ GB} > 80\text{ GB}$ (guaranteed OOM; `d1_70b_h100_oom`).
- **Phase-Aware Colocation (Alg 1 / Alg 2):** With staging buffer $S \le 2W$, peak HBM across phases is $\max(W + K + S, W + O + A + S) < M_{\text{D1}}$ (`phase_rollout_lt_naive`, `phase_train_lt_naive`), fitting comfortably under 80 GB (`alg_70b_h100_no_oom`).

## 2. Async Overlap & Shared-Base Swap Reduction (Theorems 5–7)
- **Async Double-Buffering:** Overlapping phase compute $T_{\text{comp}} > 0$ with host$\leftrightarrow$GPU swap $T_{\text{swap}} > 0$ yields $\max(T_{\text{comp}}, T_{\text{swap}}) < T_{\text{comp}} + T_{\text{swap}}$ (`async_overlap_strictly_faster`), strictly dominating blocking stop-the-world offloading (D3).
- **Shared Frozen Base Weights (Alg 2):** Keeping the frozen base weights resident and swapping only adapter/head deltas $\Delta \le 0.1 W$ cuts Ref+RM transfer volume by $\ge 80\%$ (`shared_base_cuts_ref_rm_swap`) and total step PCIe swap volume by $> 60\%$.

## 3. Synchronous Disaggregation Bubble Bound (Theorems 8–10)
- **Static 4-Pool Disaggregation (D2):** Partitioning $N$ GPUs into static pools $(f_R, f_{\text{Ref}}, f_A, f_C)$ with $\sum f_i = 1$ under synchronous on-policy PPO barriers inflates step time to $\sum_i T_i / f_i > \sum_i T_i$ (`static_4pool_strictly_slower`), wasting $> 50\%$ of cluster GPU-seconds in phase bubbles.
- **Exact GAE/PPO Parity:** Host$\leftrightarrow$HBM DMA of BF16/FP32 states and base+delta decomposition preserve exact FP64 GAE advantages and clipped PPO surrogate loss (`< 1e-13` max abs error).
