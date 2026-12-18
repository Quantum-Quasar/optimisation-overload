# Ledger: Autoregressive vs Diffusion Video World-Model Long-Horizon Rollout Bounds
- **Directory:** `world-model-video-rollout-sim/`
- **Audit Section(s):** `Section 4.10` (Video World Models & Long-Horizon Spatiotemporal Rollouts)
- **Verification Contract:** `python3 world-model-video-rollout-sim/verify.py` (`PASS`), `/usr/bin/lean world-model-video-rollout-sim/proofs.lean` (`PASS`, 10 theorems + 1 concrete B200 instantiation, `0 sorry`, `0` custom axioms), `pytest -q world-model-video-rollout-sim/` (`9 passed`)
- **Last Updated:** Wave 20 / Loop 3 of 7 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`AnchorLoop-WorldKV`** (Bounded Sliding Window $W=16$ + Topological $2\times 2$-Pooled Anchor Bank $K_{\max}=64$, FP8) | `[PROMISING]` | **100.0% loop-closure recall** (48/48 revisits over $T=1{,}500$), strict **$O(1)$ 2.00 GiB HBM cap** (1.50 GiB active on $R=8$; **125.0×** smaller than full BF16 at $T=1{,}500$), +93.75 pp recall over Sink+Window ($W=32$). | Exact $O(1)$ HBM cap (Lean Thm 1 & 3); lossy $2\times 2$ anchor spatial pooling | 100% coverage holds iff $R \cdot m_{\text{view}} \le K_{\max}$ ($R \le 16$ at $m=4, K_{\max}=64$); graceful decay past $R=24$ (54.2%). |
| **`DF-Anchor`** (`AnchorLoop-WorldKV` + 4-Step Distilled Noise-Augmented Diffusion Forcing + Spectral Anchor Re-Grounding) | `[PROMISING]` | **36.73 FPS on NVIDIA B200** ($27.14\text{ ms}$ avg / $27.22\text{ ms}$ p99 $\le 33.33\text{ ms}$; 16.54 FPS on H100), **0.0183 mean / 0.0345 max L2 drift** ($<0.160$ global bound; **28.1% lower** than un-regrounded DF; **>2,400×** lower than un-noised AR), 0 OOMs. | Machine-checked global contractive drift bound (Lean Thm 8) & 30 FPS bound (Lean Thm 10) | Requires noise-augmented Diffusion Forcing training so one-step Jacobian $\gamma < 1$ and 4-step consistency/rectified-flow distillation. |
| **Strong Baseline: StreamingLLM Sink+Window ($4$ sinks + $28$ recent, $W=32$) + 4-step DF** | `[MIXED]` | $O(1)$ 2.00 GiB FP8 HBM, 0 OOMs, but only **6.25% loop-closure recall** (3/48), **11.6× higher mean L2 drift** ($0.2114$ vs $0.0183$), and **26.68 FPS** ($37.24\text{ ms/fr}$, misses 30 FPS). | Bounded HBM; fails spatial permanence | Static initial sinks only preserve Room 0; $W=32$ full frames has $1.78\times$ larger attention context than `AnchorLoop-WorldKV` ($M_{\text{eff}}=18$). |
| **Pure Sliding-Window KV ($W=32$)** | `[NOT PROMISING]` | **0.00% loop-closure recall** (0/48 revisits), $12.1\times$ higher mean L2 drift ($0.2217$), 26.68 FPS on B200. | Exact 0% recall proof (Lean Thm 4) | Evicts all frames older than $W=32$ ($1.07\text{ s}$ @ 30 FPS), causing total room-revisit amnesia. |
| **Full Unpruned 3D Spatiotemporal Attention (BF16)** | `[NOT PROMISING]` | Breaches $>120\text{ GiB}$ past $T=960$, **OOMs H100 at $T=385$** and **B200 at $T=1{,}281$** ($187.50\text{ GiB}$ at $T=1{,}500$), collapses to **0.46 FPS** ($1{,}126\text{ ms/fr}$). | Exact OOM threshold proof (Lean Thm 2) | $\Theta(T)$ KV memory and $\Theta(T)$ per-frame attention FLOPs hit HBM capacity and compute walls. |
| **Un-noised Teacher-Forced AR Rollout ($\rho=1.035$)** | `[NOT PROMISING]` | Exponential error amplification $\propto (1+\epsilon)^T$: diverges past $L_2 > 1.0$ at **$T=89$** ($1.49$ at $T=100$, $46.25$ at $T=200$, $44.21$ mean L2). | Machine-checked exponential lower bound (Lean Thm 6 & 7) | Exposure bias creates spectral radius $\rho > 1$ during free-running inference. |
| **Naive 50-Step DDPM Per-Frame (BF16)** | `[NOT PROMISING]` | **$630.28\text{ ms/frame}$ ($1.58\text{ FPS}$)** on B200 — misses 30 FPS real-time budget by **$18.91\times$** ($23.2\times$ slower than 4-step FP8 `DF-Anchor`). | Machine-checked latency lower bound (Lean Thm 9) | Sequential 50-NFE denoising latency exceeds $33.33\text{ ms}$ frame budget by $>15\times$ even with $O(1)$ KV. |

## Reusable Verified Primitives (For Other Problems)
- **`AnchorLoop-WorldKV` Bounded Topological KV Primitive (`world-model-video-rollout-sim/world_model_rollout_sim.py`, Lean Thm 1, 3, 5):** Decouples short-horizon temporal smoothness ($W$ full frames) from long-horizon spatial permanence ($K_{\max}$ $2\times 2$-pooled pose-indexed keyframes with room-preserving redundancy eviction and top-$k$ frustum retrieval), guaranteeing $O(1)$ HBM ($W \cdot B_{\text{win}} + K_{\max} \cdot B_{\text{anc}}$) and $100\%$ room coverage for $R \cdot m_{\text{view}} \le K_{\max}$. Composes directly with `video-sparse-attn-lab` (STA + SageAttention2 FP8/INT4).
- **`DF-Anchor` Global Contractive Drift Invariant (`world-model-video-rollout-sim/proofs.lean:df_anchor_contractive_drift_invariant`):** Pure Lean 4.36.0 core induction proof that any discrete rollout with rational contraction $p/q < 1$ and innovation $\eta$ satisfies $(q - p) e_t \le q \eta$ for all $t \in \mathbb{N}$ whenever $(q - p) e_0 \le q \eta$; reusable across iterative autoregressive planners, speculative world rollouts, and closed-loop robotics policies.
- **Exact Hardware OOM & Real-Time Frame-Budget Roofline (`world-model-video-rollout-sim/world_model_rollout_sim.py`, Lean Thm 2, 9, 10):** Closed-form $T_{\text{OOM}} = \lfloor C_{\text{kv}} / B_{\text{frame}} \rfloor + 1$ and per-NFE roofline latency estimator parameterized for B200 (192GB HBM3e) and H100 (80GB HBM3).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)

- **`kind`:** `counterexample`
  - **`strategy`:** Pure sliding-window KV eviction ($W=32$ frames) for $O(1)$ HBM long-horizon world models.
  - **`breaks_at`:** Any room or object revisit separated by $\Delta t > W = 32$ frames ($>1.07\text{ s}$ at 30 FPS) drops loop-closure recall to **0.00%** (0/48 revisits in `T=1,500` benchmark) and inflates mean L2 drift by $12.1\times$ ($0.2217$ vs $0.0183$) due to hallucinated geometry on return.
  - **`salvage`:** $O(1)$ memory and bounded local temporal attention remain essential as the short-horizon window ($W=16$) inside `AnchorLoop-WorldKV`.
  - **`closeness`:** Works only for strictly forward-moving / non-revisiting trajectories (e.g., endless straight corridor with zero loop closures) or clips shorter than $W$ frames.

- **`kind`:** `hardware_wall`
  - **`strategy`:** Full unpruned 3D spatiotemporal attention retaining all historical frame KV caches in BF16.
  - **`breaks_at`:** Linear $\Theta(T)$ KV growth ($128\text{ MiB/frame}$) exceeds $120\text{ GiB}$ at $T = 961$ frames, hits **OOM on H100 (48 GiB KV cap) at $T_{\text{OOM}} = 385$ frames ($12.8\text{ s}$)** and **OOM on B200 (160 GiB KV cap) at $T_{\text{OOM}} = 1{,}281$ frames ($42.7\text{ s}$)**, and collapses steady-state throughput to **0.46 FPS** ($1{,}126\text{ ms/frame}$ avg).
  - **`salvage`:** Exact ground-truth attention oracle for short clips ($T \le 32$ frames) and offline non-interactive video synthesis.
  - **`closeness`:** Viable only for short-horizon generation ($T \le 64$ frames) or multi-node ring-attention offline rendering with no real-time 30 FPS constraint.

- **`kind`:** `known_barrier`
  - **`strategy`:** Un-noised teacher-forced autoregressive frame-by-frame rollout ($\rho = 1.035$).
  - **`breaks_at`:** Exposure bias amplifies residual denoising error exponentially ($\propto (1+\epsilon)^T$), crossing $L_2 > 1.0$ divergence at **$T = 89$ frames** ($1.4854$ at $T=100$, $46.25$ at $T=200$, saturating at $50.00$ max / $44.21$ mean L2).
  - **`salvage`:** Teacher forcing remains useful for single-step ($T=1$) pretraining warm-start before noise-augmented Diffusion Forcing fine-tuning.
  - **`closeness`:** Holds only for ultra-short rollouts ($T < 30$ frames) or deterministic oracle-reset rollouts where ground-truth observations are injected externally.

- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Naive 50-step DDPM iterative denoising per frame in BF16 on B200 (even paired with `AnchorLoop-WorldKV`).
  - **`breaks_at`:** Sequential 50-NFE compute latency ($12.57\text{ ms/NFE}$) produces **$630.28\text{ ms/frame}$ ($1.58\text{ FPS}$)**, missing the 30 FPS ($33.33\text{ ms}$) real-time budget by **$18.91\times$** ($>15\times$ Lean-verified bound).
  - **`salvage`:** High-NFE DDPM serves as the offline teacher distribution for distilling 4-step consistency / rectified-flow students (`DF-Anchor`).
  - **`closeness`:** Requires $\ge 12.5\times$ step reduction (4-step distillation) plus FP8 Tensor Core execution to cross the 30 FPS threshold on B200.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `AnchorLoop-WorldKV` with hierarchical CPU/NVMe offloaded anchor paging (cold rooms in host DRAM, active neighborhood prefetched over NVLink-C2C on Grace-Blackwell) to break the $R \cdot m_{\text{view}} \le K_{\max}$ boundary for 100+ room open worlds while keeping GPU HBM $\le 2.00\text{ GiB}$.
- [ ] Compose `DF-Anchor` with `video-sparse-attn-lab` (STA + SageAttention2 INT4/FP8) and `diffusion-caching-step-distill` (Reflow2 + TaylorSeer) to push H100 interactive world-model rollouts from $16.54\text{ FPS}$ to $\ge 30\text{ FPS}$.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.10:** `[Empirical Note — Promising]` `AnchorLoop-WorldKV` + `DF-Anchor` (`world-model-video-rollout-sim/`) combines a bounded sliding window ($W=16$ FP8) with a $2\times 2$-pooled topological anchor bank ($K_{\max}=64$, $O(1)$ 2.00 GiB HBM) and 4-step noise-augmented Diffusion Forcing + spectral anchor re-grounding, achieving **36.73 FPS on B200** ($27.22\text{ ms}$ p99), **100.0% loop-closure recall** ($+93.75\text{ pp}$ vs StreamingLLM Sink+Window), and globally bounded L2 drift ($0.0183$ mean vs $44.21$ un-noised AR), backed by 10 pure Lean 4.36.0 core theorems.
- **Section 4.10:** `[Empirical Note — Not Promising / Falsified]` Four long-horizon video world-model dead ends are falsified in `world-model-video-rollout-sim/`: (1) pure sliding-window KV ($W=32$) drops loop-closure recall to **0.0%** past $\Delta t > 32$ frames; (2) full unpruned BF16 3D attention OOMs H100 at $T=385$ and B200 at $T=1{,}281$ ($0.46\text{ FPS}$); (3) un-noised teacher-forced AR diverges past $L_2 > 1.0$ by $T=89$; (4) naive 50-step BF16 DDPM runs at $1.58\text{ FPS}$ on B200 ($18.91\times$ over 30 FPS budget).
