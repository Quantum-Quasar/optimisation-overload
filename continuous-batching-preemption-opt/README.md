# Continuous Batching KV-Cache Preemption Optimization (`continuous-batching-preemption-opt`)

**Wave 18 Research Lab** — Investigates KV-cache preemption policies under vLLM-style PagedAttention continuous batching during heavy-tailed bursty arrivals and strict TTFT/TPOT SLOs.

## 1. Problem Statement & Exact Hardware Cost Model

Under continuous batching on an **NVIDIA H100-SXM5** (FP8 Tensor Cores + FP16 256 KiB/tok GQA-8 KV cache, 16-token PagedAttention blocks, 1,536-block = 24,576-token active HBM KV pool) paired with **PCIe Gen5 x16** host DMA (32.77 GB/s effective scattered round-trip DMA), bursty arrivals and heavy-tailed decode lengths exhaust HBM KV blocks and force preemption.

For a request of total length $L$ with $L_p$ prefix-cached tokens ($L_u = L - L_p$ uncached suffix):

$$T_{\text{swap}}(L, L_p) = s_0 + s_1 L_u, \qquad T_{\text{recomp}}(L, L_p) = c_0 + c_1 L_u + c_2 (L^2 - L_p^2)$$

with $s_0 = 1.70\text{ ms}$, $s_1 = 0.016\text{ ms/tok}$, $c_0 = 0.20\text{ ms}$, $c_1 = 0.012\text{ ms/tok}$, $c_2 = 1.5\times 10^{-6}\text{ ms/tok}^2$.

- **Exact Crossover ($L_p = 0$):** Setting $T_{\text{swap}}(L, 0) = T_{\text{recomp}}(L, 0)$ yields $3L^2 - 8000L - 3{,}000{,}000 = 0$, giving the exact integer crossover **$L^* = 3000$ tokens** ($T_{\text{swap}}(3000) = T_{\text{recomp}}(3000) = 49.70\text{ ms}$).
  - For $L < 3000$: **Recompute** strictly dominates PCIe5 swap (up to $1.72\times$ faster single-stream and $3.53\times$ faster under 4-way PCIe5 DMA contention at $L=256$).
  - For $L > 3000$: **PCIe5 Swap** strictly dominates recompute as quadratic $O(L^2)$ FlashAttention-2 prefill explodes ($1.89\times$ slower at $L=12288$, $2.27\times$ at $L=16384$).
  - **Prefix-Hit Shift:** High prefix cache hits ($L_p \to L$) shrink $L_u$ so fixed DMA setup $s_0 - c_0$ re-dominates (e.g., at $L=3200 > L^*$ with $95\%$ prefix hit, `RECOMPUTE` beats `SWAP`).

## 2. Policies Compared

1. **Always-Recompute (`always_recompute`)**: Standard vLLM recompute mode (FCFS-evict-newest, full-request eviction, full recompute on resume).
2. **Always-Swap-to-CPU (`always_swap`)**: Standard vLLM PCIe5 swap mode (FCFS-evict-newest, full-request swap-out/swap-in over PCIe5).
3. **Naive FCFS Without Admission Control (`naive_fcfs_no_admission`)**: Greedy admission with zero backpressure, force-evicting running decode requests once sustained overload builds backlog.
4. **Novel `HybridPreempt-SLO` (`hybrid_preempt_slo`)**:
   - **Exact Cost-Crossover Selector**: Chooses `SWAP` vs `RECOMPUTE` per request from $(L, L_p)$ and concurrent PCIe5 contention.
   - **Partial-Chunked Preemption + Prefix Pinning**: Pins shared prefix blocks in HBM and evicts only the minimum uncached suffix chunk needed to clear the HBM deficit.
   - **Shortest-Remaining-Work (SRPT) Prioritization**: Evicts the running request with largest remaining work and admits/resumes short-remaining-work / tight-slack requests first.
   - **Backpressure Admission Control**: Enforces HBM capacity invariant (`used_blocks <= 1536`, 0 violations) and prevents overload KV live-lock.

## 3. Headline Quantitative Results (`seed=42`)

### Regime Comparison (Goodput = Meets Both TTFT & TPOT SLOs)

| Regime | Policy | Goodput | P95 TTFT (ms) | P95 TPOT (ms) | Preemptions (Sw/Rc/Part) | Preempt Overhead (ms) | Waste % | Completed |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mixed_bursty` ($\rho=0.95$) | `always_recompute` | 60.0% | 8,416.2 | 27.6 | 7 (0/7/0) | 161.1 | 0.2% | 120/120 |
| `mixed_bursty` ($\rho=0.95$) | `always_swap` | 62.5% | 8,357.9 | 27.4 | 6 (6/0/0) | 161.4 | 0.2% | 120/120 |
| `mixed_bursty` ($\rho=0.95$) | `naive_fcfs_no_admission` | 49.2% | 10,546.4 | 53.4 | 59 (0/59/0) | 3,210.5 | 4.7% | 120/120 |
| `mixed_bursty` ($\rho=0.95$) | **`hybrid_preempt_slo`** | **64.2%** | **5,686.4** | **26.4** | 2 (1/1/2) | **6.5** | **0.0%** | **120/120** |
| `short_burst` ($L < L^*$) | `always_swap` | 61.7% | 2,611.8 | 27.8 | 23 (23/0/0) | 367.9 | 1.6% | 120/120 |
| `short_burst` ($L < L^*$) | `always_recompute` | 63.3% | 2,572.4 | 26.9 | 26 (0/26/0) | 300.7 | 1.3% | 120/120 |
| `short_burst` ($L < L^*$) | **`hybrid_preempt_slo`** | **70.8%** | **2,523.0** | **25.4** | 33 (0/33/33) | **72.9** | **0.3%** | **120/120** |
| `long_burst` ($L > L^*$) | `always_recompute` | 38.5% | 13,648.2 | 26.0 | 6 (0/6/0) | 698.0 | 0.4% | 96/96 |
| `long_burst` ($L > L^*$) | `always_swap` | 38.5% | 13,648.2 | 26.1 | 8 (8/0/0) | 758.9 | 0.5% | 96/96 |
| `long_burst` ($L > L^*$) | **`hybrid_preempt_slo`** | **39.6%** | 16,602.8 | 31.6 | 27 (17/10/27) | **102.7** | **0.1%** | **96/96** |
| `overload` ($\rho=1.15$) | `naive_fcfs_no_admission` | 38.3% | 20,538.9 | 246.0 | 1,533 (0/1533/0) | 48,986.9 | 56.1% | 98/120 |
| `overload` ($\rho=1.15$) | **`hybrid_preempt_slo`** | **46.7%** | **10,633.4** | **26.6** | 21 (6/15/21) | **63.4** | **0.1%** | **120/120** |

### Overload Live-Lock Cliff (`Naive FCFS No-Admission` vs `HybridPreempt-SLO`)

| Load $\rho$ | Naive Preemptions | Naive Waste % | Naive Completed | Naive Goodput | Hybrid Goodput | Hybrid Waste % |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.95 | 9 | 0.4% | 120/120 | 70.0% | 66.7% | 0.1% |
| 1.00 | 13 | 1.4% | 120/120 | 52.5% | 64.2% | 0.1% |
| 1.05 | 31 | 2.3% | 120/120 | 54.2% | 61.7% | 0.1% |
| 1.15 | **1,533** | **56.1%** | **98/120** | **38.3%** | **46.7%** | **0.1%** |
| 1.25 | **1,303** | **62.7%** | **79/120** | **30.8%** | **50.0%** | **0.1%** |

## 4. Machine-Checked Lean 4 Proofs (`proofs.lean`)

10 pure Lean 4 `Init` theorems (ZERO `import Mathlib`, ZERO `sorry`, ZERO custom `axiom`s):
- `swap_vs_recompute_crossover_exact`: Exact cleared-denominator integer crossover at $L^* = 3000$.
- `general_quadratic_crossover_monotonicity`: Symbolic monotonicity of quadratic recompute dominance above crossover.
- `prefix_hit_work_reduction`: Strict linear + quadratic work reduction for $L_p \ge 1$.
- `hybrid_min_dominance`, `hybrid_list_le`, `hybrid_strict_workload_dominance`: Pointwise and strict mixed-workload dominance of `min(swap, recomp)`.
- `kv_memory_capacity_invariant_step` & `kv_memory_capacity_invariant_trace`: Single-step and inductive trace proof that HBM usage never exceeds `cap`.
- `partial_chunked_eviction_savings`: Strict cost reduction of partial-chunked deficit eviction over full-request eviction.
- `admission_control_queue_stability`: Queue boundedness for $\lambda_{\text{admit}} \le \mu$ vs linear unbounded divergence for $\lambda > \mu$ ($\rho > 1$).

## 5. Reproduction Commands

```bash
$HOME/.elan/bin/lean continuous-batching-preemption-opt/proofs.lean
python3 continuous-batching-preemption-opt/verify.py
python3 -m pytest continuous-batching-preemption-opt/
```
