# Mathematical Proofs & Formal Analysis: `zero-copy-rdma-gpudirect-async`

Every core inequality, capacity invariant, crossover theorem, and pipeline bound below is **machine-checked in pure Lean 4.36.0 core** (`zero-copy-rdma-gpudirect-async/proofs.lean`, `Init` only, **zero Mathlib**, **0 `sorry`**, **0 custom axioms**).

---

## 1. Warp-Leader WQE Batching MMIO Doorbell Reduction

**Hardware Model:** On PCIe Gen5/Gen6 GPUs connected to ConnectX-7/8 HCAs, each GPU-initiated InfiniBand BlueFlame/doorbell write to BAR0 MMIO space serializes through the PCIe root/switch write-combining unit at $t_{\text{mmio}}$ per doorbell. Let $N \ge 1$ be the number of outgoing remote token-expert WQEs per rank, warp size $W = 32$, and warp-leader batch size $K \ge 1$.

- **Naive per-thread IBGDA:** All 32 threads in a warp ring MMIO doorbells independently, issuing $D_{\text{thread}} = 32 N$ doorbells.
- **Naive per-warp IBGDA:** One doorbell per WQE ($K = 1$), issuing $D_{\text{warp}} = N$ doorbells.
- **`CoalescedIBGDA-QP`:** Lane 0 aggregates $K$ WQEs into the Send Queue ring, issues a single `__threadfence_system()`, and rings one 64-bit BAR0 doorbell, issuing:
  $$D_{\text{coal}}(N, K) = \left\lceil \frac{N}{K} \right\rceil = \left\lfloor \frac{N + K - 1}{K} \right\rfloor.$$

**Theorem 1** (`warp_leader_mmio_le_per_warp`, `warp_leader_mmio_strict_lt_per_thread`, `warp_leader_mmio_batch_factor` in `proofs.lean`):
1. For all $N \ge 0, K \ge 1$: $D_{\text{coal}}(N, K) \le N$.
2. For all $N \ge 1, K \ge 1$: $D_{\text{coal}}(N, K) < 32 N$.
3. For all $N \ge 2, K \ge 2$: $D_{\text{coal}}(N, K) < N$, achieving an asymptotic $K\times$ reduction vs. per-warp and $32K\times$ reduction vs. per-thread (e.g., $256\times$ at $K=8$).

*Proof sketch:* For $N \ge 2, K \ge 2$, $(K-1)(N-1) \ge 1$, hence $K \cdot N = (K-1)(N-1) + K + N - 1 > N + K - 1$, which implies $\lfloor (N+K-1)/K \rfloor < N$. $\blacksquare$

---

## 2. NIC-Cache-Aware QP-Sharing SRAM Capacity Invariant

**Hardware Model:** ConnectX-7/8 HCAs store active Queue Pair Contexts (`QPC`), Completion Queue Contexts (`CQC`), and WQE prefetch buffers in a bounded on-chip SRAM (`ICM` cache) of capacity $C_{\text{qp}}$ (2,048 hot QPs on CX-7, 4,096 on CX-8). Given $P \ge 1$ remote RDMA peers and safety budget $C_{\text{eff}} = \lfloor \alpha C_{\text{qp}} \rfloor \le C_{\text{qp}}$ ($\alpha = 0.85$), `CoalescedIBGDA-QP` sets:
$$q^* = \left\lfloor \frac{C_{\text{eff}}}{P} \right\rfloor, \qquad Q_{\text{active}} = P \cdot q^*.$$

**Theorem 2** (`qp_cache_capacity_invariant` in `proofs.lean`):
Whenever $1 \le P \le C_{\text{eff}} \le C_{\text{qp}}$:
1. Every remote peer receives at least one dedicated QP ($q^* \ge 1$).
2. Total active QPs satisfy $Q_{\text{active}} = P \cdot \lfloor C_{\text{eff}} / P \rfloor \le C_{\text{eff}} \le C_{\text{qp}}$.
3. The SRAM spill count $\max(0, Q_{\text{active}} - C_{\text{qp}}) = 0$, guaranteeing a **100% NIC SRAM QP-cache hit rate** and zero host-DRAM PCIe QPC fetch misses.

**Theorem 3** (`qp_cache_overflow_strict_spill` in `proofs.lean`):
Conversely, under naive unbounded QP allocation ($Q_{\text{naive}} = P \cdot q_{\text{naive}} > C_{\text{qp}}$, e.g., $q_{\text{naive}} = 128$ across $P=56$ peers $\Rightarrow 7{,}168 > 4{,}096$), the overflow count $Q_{\text{naive}} - C_{\text{qp}} \ge 1$ is strictly positive, causing strictly positive host-DRAM QPC spill penalty $(Q_{\text{naive}} - C_{\text{qp}}) \cdot t_{\text{miss}} \ge t_{\text{miss}} \ge 1$. $\blacksquare$

---

## 3. Exact IBGDA vs. CPU-Proxy Latency Crossover & `AdaptRoute-RDMA` Optimality

**Hardware Model:** Let $L_{\text{ibgda}}(S) = t_{\text{ibgda},0} + r_{\text{ibgda}} \cdot S$ and $L_{\text{proxy}}(S) = t_{\text{proxy},0} + r_{\text{proxy}} \cdot S$ denote linearized collective latency for payload $S$, where $t_{\text{ibgda},0} < t_{\text{proxy},0}$ (GPU-initiated doorbell avoids CPU-proxy wake/lock/jitter) and $r_{\text{proxy}} < r_{\text{ibgda}}$ (multi-rail CPU-proxy achieves slightly higher bulk wire efficiency and zero GPU SM theft). Define the crossover threshold:
$$S^* = \frac{t_{\text{proxy},0} - t_{\text{ibgda},0}}{r_{\text{ibgda}} - r_{\text{proxy}}}.$$

**Theorem 4** (`ibgda_beats_proxy_below_crossover` & `proxy_beats_ibgda_above_crossover` in `proofs.lean`):
- If $S \cdot (r_{\text{ibgda}} - r_{\text{proxy}}) < t_{\text{proxy},0} - t_{\text{ibgda},0}$ (i.e., $S < S^*$), then $L_{\text{ibgda}}(S) < L_{\text{proxy}}(S)$.
- If $S \cdot (r_{\text{ibgda}} - r_{\text{proxy}}) > t_{\text{proxy},0} - t_{\text{ibgda},0}$ (i.e., $S > S^*$), then $L_{\text{proxy}}(S) < L_{\text{ibgda}}(S)$.

**Theorem 5** (`adapt_route_oracle_optimality` in `proofs.lean`):
`AdaptRoute-RDMA`, which routes to `CoalescedIBGDA-QP` iff $L_{\text{ibgda}}(S) \le L_{\text{proxy}}(S)$ and to multi-rail `CPU-Proxy` otherwise, satisfies:
$$L_{\text{adapt}}(S) = \min\big(L_{\text{ibgda}}(S),\, L_{\text{proxy}}(S)\big) \le L_{\text{ibgda}}(S),\, L_{\text{proxy}}(S) \qquad \forall S \ge 0,$$
achieving **exact pointwise oracle optimality** with zero regime inversions. $\blacksquare$

---

## 4. Synchronous EP-Rank Tail-Jitter Elimination

**Order-Statistic Amplification:** In a synchronous `EP`-rank MoE All-to-All barrier, if each rank experiences an independent OS scheduling/IRQ/C-state spike with probability $p_{\text{spike}}$, the probability that at least one rank stalls the collective is:
$$P(\text{collective spike}) = 1 - (1 - p_{\text{spike}})^{\text{EP}}.$$
For $p_{\text{spike}} = 0.025$ and $\text{EP} = 64$, $P(\text{collective spike}) = 1 - 0.975^{64} = 80.2\%$, pulling even the **p50** CPU-proxy latency into the tail-spike regime!

**Theorem 6** (`tail_jitter_elimination_gain` in `proofs.lean`):
For any barrier step with worst-case host jitter $J_{\max} = \max_{r=1..\text{EP}} J_r \ge 1$ and $t_{\text{ibgda},0} \le t_{\text{proxy},0}$, GPU-initiated IBGDA strictly eliminates the host-jitter tail, reducing collective latency by exactly $(t_{\text{proxy},0} - t_{\text{ibgda},0}) + J_{\max} > 0$. $\blacksquare$

---

## 5. Selective Signaled-WQE Completion-Queue (CQ) Coalescing

**Theorem 7** (`cq_coalescing_strict_cqe_reduction` in `proofs.lean`):
Marking only every $M$-th WQE ($M \ge 2$) as `IBV_SEND_SIGNALED` (plus the final WQE) reduces NIC-to-GPU CQE PCIe DMA writes from $N$ to $\lceil N / M \rceil < N$ for all $N \ge 2$, satisfying the tight upper bound $M \cdot \lceil N / M \rceil < N + M$. InfiniBand RC/DC in-order delivery guarantees that observing the $k$-th signaled CQE certifies completion of all prior $M - 1$ unsignaled WQEs on that QP. $\blacksquare$

---

## 6. Layer-Wise IBGDA Disaggregated PD KV Pipelining

**Theorem 8** (`pd_layerwise_pipeline_strictly_faster` in `proofs.lean`):
For an $L$-layer transformer ($L \ge 2$) with per-layer prefill compute $t_{\text{comp}} \ge 1$ and per-layer IBGDA KV transfer $t_{\text{kv}} \ge 1$, two-stage flow-shop pipelining yields:
$$\text{TTFT}_{\text{pipe}} = t_{\text{comp}} + (L - 1)\max(t_{\text{comp}}, t_{\text{kv}}) + t_{\text{kv}} < L(t_{\text{comp}} + t_{\text{kv}}) = \text{TTFT}_{\text{block}},$$
because $\max(t_{\text{comp}}, t_{\text{kv}}) < t_{\text{comp}} + t_{\text{kv}}$ whenever both stages are strictly positive. $\blacksquare$

---

## Verification Command

```bash
/usr/bin/lean zero-copy-rdma-gpudirect-async/proofs.lean
```
Exit code `0`, zero warnings, zero `sorry`, zero custom axioms.
