# Ledger: Low-Communication & Geo-Distributed Training (DiLoCo, DeMo, PowerSGD & Hybrids)
- **Directory:** `diloco-demo-comms/`
- **Audit Section(s):** `Section 4.6.3`
- **Verification Contract:** `python3 diloco-demo-comms/verify.py` (`PASS` — 8/8 deterministic tests in 0.20s; `claim.json` verified)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **P1: DeMo (1D/2D Ortho DCT Top-$k$ + Built-In Error Feedback)** | `[PROMISING]` | Beats SyncDDP-M4 by **`-0.0896` to `-0.1032` nats** (`2.6630`–`2.6765` vs. `2.7662`; `370.7`–`426.4` vs. `549.3` steps to `2.95`) at **`5.1×`–`20.4×`** less comm (`85×` at LLM $64\times 64$ chunks); **`14.78×`** wall-clock speedup on 10G WAN, **`2.40×`** on 100G RoCE. | Approximate (changes trajectory) | Sign-normalized sparse DCT acts as a strong regularizer; **requires** error feedback ($m_t \leftarrow m_t - q_t$) and still hits the $H=1$ RTT latency wall ($B^*_{\text{WAN}} = \infty$) on 40 ms WAN. |
| **P2: DiLoCo + Blockwise INT8 / INT4-EF Outer Pseudo-Gradients** | `[PROMISING]` | At $H=200$, **DiLoCo-INT8** (`2.8826`, `387.8×` less comm) and **DiLoCo-INT4-EF** (`2.8822`, `711.1×` less comm) match/beat BF16 DiLoCo (`2.8826`, `200.0×`) with **zero loss degradation** (`-0.0004` to `+0.0000` nats), cutting 7B 40 ms WAN $B^*$ from $\infty$ (DDP) to **`2.25 Gbps`** ($H=500$ INT8) and reaching **`21.12×`** speedup on 10G WAN (`94.2%` eff MFU). | Approximate | Dense low-bit quantization preserves the diffuse multi-step energy of outer pseudo-gradients $\Delta_m = \theta^{(t-1)} - \theta_m^{(t,H)}$, whereas sparse top-$k$/DCT truncation fails. |
| **P3: Hierarchical DeMo (Intra-Island) + DiLoCo-INT8 (Inter-Island WAN)** | `[PROMISING]` | Matches SyncDDP within **`+0.0051` nats** (`2.7713` vs. `2.7662`; `553.5` vs. `549.3` steps to `2.95`) while cutting total bytes **`29.0×`** and WAN bytes **`~580×`** (`0.242 MB` WAN total), beating pure DiLoCo-M4-H200 by **`-0.1113` nats** (`2.7713` vs. `2.8826`). | Approximate | Combines DeMo's step-wise convergence advantage over commodity intra-island Ethernet with DiLoCo-INT8's $H$-step RTT amortization across geo-distributed WAN islands. |
| **P4: PowerSGD (Warm-Started Rank-$r$ + QR + EF + 1D/Emb Bypass)** | `[MIXED]` | Stays within **`+0.0164` to `+0.0381` nats** of SyncDDP (`2.7826`–`2.8042` at $r \in \{4, 2, 1\}$) with `3.3×`–`5.9×` reduction on compact Transformer (`~16×` on 7B LLM $\to$ `10.14×` on 10G WAN, `2.37×` on 100G RoCE). | Approximate | Strictly dominated by DeMo on 100G RoCE (higher codec cost, lower compression) and by DiLoCo on 10G WAN ($H=1$ latency wall $B^*_{\text{WAN}} = \infty$). |
| **P5: DeMo Without Error Feedback (`use_error_feedback=False`)** | `[NOT PROMISING]` | Collapses by **`+0.3849` to `+0.4129` nats** (`3.0603` vs. `2.6754` at $k=2$; `3.0894` vs. `2.6765` at $k=1$), never reaching `2.95` target loss. | Approximate | Discarding unextracted DCT frequencies every step injects permanent bias into the momentum trajectory. |
| **P6: PowerSGD Without 1D/Emb Bypass or Error Feedback** | `[NOT PROMISING]` | Removing 1D/emb bypass degrades **`+0.0523` nats** (`2.8565` vs. `2.8042`); removing EF degrades **`+0.1038` nats** (`2.8963` vs. `2.7925`); removing both collapses **`+0.2910` nats** vs. SyncDDP (`3.0572`). | Approximate | Low-rank projection destroys 1D RMSNorm/embedding capacity and truncates high-rank attention/FFN singular tails without EF recovery. |
| **P7: DiLoCo Outer Nesterov Limits (FedAvg, Low Outer-Step Budget, High-LR Overshoot)** | `[NOT PROMISING]` | Outer Nesterov (`0.7/0.9`) beats FedAvg at $H=50$ (`-0.0454` nats) and $H=200$ (`-0.0257` nats), but **loses to FedAvg** at $H=500$ (`+0.0098`) and $H=1000$ (`+0.0884` nats, `2.9997` vs. `2.9113` with only 2 outer steps) and **overshoots by `+0.1070` nats** (`2.7972` vs. `2.6902`) when `inner_lr=3e-3` is near ceiling. | Approximate | Steady-state Nesterov gain $\frac{\eta_{\text{outer}}}{1-\mu_{\text{outer}}} = 7\times$ requires $\ge 8$–$10$ outer steps and a well-conditioned inner LR; otherwise outer momentum overshoots. |
| **P8: Sparse Outer Compression (TopK/DCT) & Naive Stale-1 Streaming DiLoCo** | `[NOT PROMISING]` | `DiLoCo-TopK10-EF` (`3.0100`, `+0.1274` nats) and `DiLoCo-DCT-TopK-EF` (`3.0366`, `+0.1540` nats) fail to reach `2.95`; naive whole-model 1-round stale `StreamingDiLoCo` diverges by **`+0.4207` nats** (`3.3033`). | Approximate | $H$-step pseudo-gradients are spectrally/spatially dense (too few outer steps for sparse EF); whole-model 1-round staleness overwrites $H$ steps of local progress. |
| **P9: Compression (DeMo / PowerSGD) on 400 Gbps InfiniBand NDR** | `[NOT PROMISING]` | **Regime inversion:** SyncDDP already achieves **100% backward-pass overlap** (`0.0%` exposed comm, `99.1%` eff MFU), making PowerSGD (**`0.95×`**) and DeMo (**`0.96×`**) **4%–5% slower** in wall-clock. | Approximate | In the communication-free regime ($t_{\text{comm}} \le \eta_{\text{ov}} t_{\text{comp}}$), any $4\%$–$5.5\%$ DCT/QR codec overhead is pure net wall-clock loss. |

## Reusable Verified Primitives (For Other Problems)
- **Exact Latency-Aware Break-Even Bandwidth Law (`analytical_model.py:breakeven_bandwidth_gbps`):**
  $$B^*(N, H, M, c, F_{\text{island}}, D_{\text{local}}, \alpha, \epsilon) = \frac{2(M-1)}{M} \cdot \frac{N b}{c \left(\epsilon H \cdot \frac{6 N D_{\text{local}}}{F_{\text{island}}} - 2(M-1)\alpha\right)}$$
  Verified to `< 1e-12` relative error. Establishes both the **zero-latency scale invariance in $N$** ($B^*_{\text{ideal}} \propto \frac{F_{\text{island}}}{c H D_{\text{local}} \epsilon}$) and the **exact RTT latency wall** ($B^* = \infty$ whenever $2(M-1)\alpha \ge \epsilon H t_{\text{comp}}$).
- **Orthonormal 1D/2D Chunked DCT Top-$k$ with Error-Feedback Conservation (`algorithms.py:dct_topk_extract`):** Exact Parseval-preserving frequency extractor satisfying $q_t + (m_t - q_t) = m_t$ to `< 1e-12` and exact byte accounting (`(2 + idx_bytes) * n_chunks * k`).
- **Blockwise INT8 / INT4+EF Outer Pseudo-Gradient Quantizer (`algorithms.py:quantize_blockwise`):** Drop-in 2×–3.6× additional compression on top of DiLoCo with `< 0.0004` nat delta at $H=200$.
- **$\sqrt{H}$ Straggler-Amortization Barrier Model (`analytical_model.py:simulate_wall_clock`):** Quantifies how $H$-step local training shrinks per-island compute-jitter CV by $1/\sqrt{H}$, reducing multi-island barrier tail wait relative to $H=1$ DDP.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)

- **`kind`:** `false_step`
  - **`strategy`:** DeMo without built-in error feedback (extracting top-$k$ DCT coefficients from local momentum $m_t$ without subtracting $q_t$ from $m_t$).
  - **`breaks_at`:** Removing $m_t \leftarrow m_t - q_t$ causes `+0.3849` nats degradation at $k=2$ (`3.0603` vs. `2.6754`) and `+0.4129` nats at $k=1$ (`3.0894` vs. `2.6765`), stalling above `3.05` and failing to reach `2.95` target loss.
  - **`salvage`:** The orthonormal 1D/2D DCT chunk extractor (`dct_topk_extract`) and sparse AllGather byte layout remain valid and optimal once error feedback is restored.
  - **`closeness`:** Exact 1-line fix (`mom[m][k] -= q_mk`) restores full convergence and beats SyncDDP by `-0.09` nats.

- **`kind`:** `known_barrier`
  - **`strategy`:** Naive PowerSGD compressing all tensors (including 1D RMSNorm and embeddings) and/or disabling error feedback on Transformer layers.
  - **`breaks_at`:** Compressing 1D/embeddings at $r=1$ degrades `+0.0523` nats (`2.8565` vs. `2.8042`); disabling EF at $r=2$ degrades `+0.1038` nats (`2.8963` vs. `2.7925`); disabling both collapses `+0.2910` nats vs. SyncDDP (`3.0572`).
  - **`salvage`:** Warm-started thin-QR power iteration recovers exact rank-$r$ matrices to `< 1e-12` relative error and remains usable on 100G RoCE when 1D/embeddings bypass compression and EF is active.
  - **`closeness`:** Requires both `bypass_1d_and_emb=True` and `use_error_feedback=True`; even then, $H=1$ hits the 40 ms WAN latency wall ($B^*_{\text{WAN}} = \infty$).

- **`kind`:** `regime_inversion`
  - **`strategy`:** Deploying DiLoCo outer Nesterov momentum ($\eta=0.7, \mu=0.9$) in either (a) low outer-step-count regimes ($H \ge 500$ with $\le 4$ outer syncs) or (b) near-ceiling inner learning rates (`inner_lr=3e-3`).
  - **`breaks_at`:** At $H=1000$ (2 outer steps), Nesterov degrades `+0.0884` nats vs. FedAvg (`2.9997` vs. `2.9113`); at `inner_lr=3e-3` ($H=50$), Nesterov overshoots FedAvg by `+0.1070` nats (`2.7972` vs. `2.6902`) due to $7\times$ steady-state velocity amplification.
  - **`salvage`:** Outer Nesterov (`0.7/0.9`) delivers a genuine `-0.0454` nat ($H=50$) and `-0.0257` nat ($H=200$) gain over FedAvg whenever `inner_lr` is below the AdamW instability ceiling and total outer steps $\ge 10$.
  - **`closeness`:** Revives immediately by scaling $\mu_{\text{outer}}$ down (or using FedAvg $\mu=0$) when $T/H < 8$, and co-tuning `inner_lr` to $0.2\times$–$0.3\times$ of the single-node max stable LR.

- **`kind`:** `counterexample`
  - **`strategy`:** Applying aggressive sparse truncation (TopK-10% or DCT Top-4/64 with EF) to DiLoCo's $H=200$ outer pseudo-gradients, or overlapping WAN sync via naive whole-model 1-round staleness (`StreamingDiLoCo-stale1`).
  - **`breaks_at`:** Sparse outer compression loses `+0.1274` to `+0.1540` nats (`3.0100`/`3.0366` vs. `2.8826`) because $H$-step pseudo-gradients are dense and 10 outer syncs cannot amortize 90%–94% truncation. Whole-model 1-round staleness diverges `+0.4207` nats (`3.3033`) by resetting islands to a 200-step-stale checkpoint.
  - **`salvage`:** Dense blockwise INT8 (`387.8×` reduction, `2.8826`) and INT4+EF (`711.1×` reduction, `2.8822`) preserve 100% of BF16 DiLoCo accuracy.
  - **`closeness`:** Overlapping DiLoCo WAN sync without divergence requires **layer-sharded / staggered partial-parameter streaming** (syncing $1/L$ layers every $H/L$ steps) or local-global interpolation rather than whole-model 1-round delay.

- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Running DeMo or PowerSGD on high-bandwidth monolithic 400 Gbps InfiniBand NDR clusters where SyncDDP already overlaps 100% of gradient AllReduce with the backward pass.
  - **`breaks_at`:** At 7B LLM scale ($32\times$ H100/island, $M=4$), SyncDDP has `0.0%` exposed comm (`99.1%` eff MFU); DeMo (`0.96×`, `95.3%` eff MFU) and PowerSGD (`0.95×`, `94.0%` eff MFU) suffer a 4%–5% wall-clock regression from DCT/QR codec overhead.
  - **`salvage`:** Exact $B^*$ formula predicts the exact fabric crossover: compression only wins when link bandwidth $B < B^*(\epsilon = \eta_{\text{ov}})$, i.e., $\lesssim 250\text{ Gbps}$ for 7B/32×H100 (100G RoCEv2 gives `2.37×`–`2.40×`, 10G WAN gives `10.1×`–`14.8×`).
  - **`closeness`:** Becomes net positive again on 400G IB only if microbatch $D_{\text{local}}$ shrinks so $t_{\text{comp}}$ drops below $t_{\text{comm}}/\eta_{\text{ov}}$, or if fused Triton/CUDA kernels cut DCT/QR overhead below `< 0.5%`.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Implement and benchmark **layer-sharded Streaming-DiLoCo** (staggering $1/L$ layer syncs every $H/L$ steps) to achieve 100% WAN overlap without whole-model 1-round staleness divergence.
- [ ] Test **Hierarchical DeMo + DiLoCo-INT4-EF** at $M=8$ ($4$ WAN islands $\times 2$ Ethernet workers) and measure cross-island drift under heterogeneous (non-IID) data shards.
- [ ] Benchmark fused CUDA/Triton 2D DCT-II + top-$k$ kernels to determine whether DeMo codec overhead can be pushed below `1%` on 400G IB.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.6.3 (DeMo & Error Feedback):** `[Empirical Note — Promising / Verified Failure Mode]` Measured 2000-step Transformer LM runs confirm **DeMo (1D/2D ortho DCT top-$k$ + built-in error feedback)** beats SyncDDP by `-0.0896` to `-0.1032` nats at `5.1×`–`20.4×` lower communication (`14.78×` simulated speedup on 10G WAN, `2.40×` on 100G RoCEv2), while disabling error feedback is `[Not Promising]` (`+0.385` to `+0.413` nats collapse).
- **Section 4.6.3 (DiLoCo Outer Quantization, Hierarchical Composition & Failure Modes):** `[Empirical Note — Promising / Not Promising]` Pairing DiLoCo ($H=200$) with **dense blockwise INT8 (`387.8×`) or INT4+EF (`711.1×`)** outer quantization preserves BF16 DiLoCo loss within `0.0004` nats (`21.12×` speedup on 10G WAN; 40 ms WAN $B^*$ drops from $\infty$ to `2.25 Gbps` at $H=500$ INT8), and **Hierarchical DeMo + DiLoCo-INT8** matches SyncDDP within `+0.0051` nats while cutting WAN bytes `~580×`. Conversely, **sparse outer compression (TopK/DCT)** (`+0.127`–`+0.154` nats), **naive whole-model stale-1 Streaming-DiLoCo** (`+0.421` nats), and **outer Nesterov at $\le 4$ outer steps or near-ceiling inner LR** (`+0.088`–`+0.107` nats vs. FedAvg) are `[Not Promising]`.
- **Section 4.6.3 (Break-Even Bandwidth $B^*$ & 400G IB Regime Inversion):** `[Empirical Note — Regime Boundary]` Closed-form $B^*$ analysis proves every $H=1$ method (DDP, PowerSGD, DeMo) hits an inescapable **RTT latency wall** ($B^*_{\text{WAN}} = \infty$) on 40 ms WAN links when $2(M-1)\alpha \ge \epsilon t_{\text{comp}}$; conversely, on **400 Gbps InfiniBand NDR** where SyncDDP achieves 100% backward-pass overlap (`0.0%` exposed comm), PowerSGD (`0.95×`) and DeMo (`0.96×`) are `[Not Promising]` due to 4%–5.5% codec overhead.
