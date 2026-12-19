# CUDA Graph Dynamic Shape Bucketing (`cuda-graph-dynamic-shape-bucketing-optbucket`)

**Wave 18 Research Lab** — Optimal CUDA Graph capture bucketing under variable batch size & sequence length distributions (Zipfian, bimodal RAG, uniform), balancing **graph-capture HBM footprint** ($M_{\text{graph}}$), **padding FLOP waste**, and **eager-fallback CPU launch overhead**.

## 1. Problem Formulation

Modern LLM serving engines (vLLM, SGLang, TensorRT-LLM) rely on CUDA Graphs to eliminate CPU kernel-launch walls ($L \cdot t_{\text{launch}} \approx 2080\,\mu\text{s}$ for 320 kernels at $6.5\,\mu\text{s}$/kernel on an H100 SXM5 TP=4 rank running Llama-3-8B-FP8) by replacing host-side per-kernel dispatch with a single `cudaGraphLaunch` ($25\,\mu\text{s}$). However, CUDA Graphs require static tensor shapes, creating a three-way systems trade-off:

1. **HBM Capture Memory Budget:** Each captured graph allocates static activation/node workspace $m_{\text{graph}} = 256\text{ MB}$. Under a strict graph pool cap $M_{\text{graph}} = 4096\text{ MB}$ (preserving 68 GB KV cache on an 80 GB H100), at most $K_{\max} = \lfloor M_{\text{graph}} / m_{\text{graph}} \rfloor = 16$ graphs can be captured. Capturing every distinct shape triggers HBM OOM at $N \ge 17$.
2. **Padding FLOP Waste:** Padding an actual shape $x$ up to a captured bucket $b \ge x$ wastes $\frac{b - x}{b}$ of executed compute. Power-of-2 buckets suffer up to $50\%$ padding waste ($2\times$ compute) on peaks just above $2^m$, while linear uniform buckets suffer $>80\%$ waste under Zipfian skew.
3. **Eager-Fallback Launch Wall:** Pure eager execution hits the CPU launch wall for all $B < B_{\text{cross}} = 38$, but above $B_{\text{cross}}$ eager fallback is faster than excessive padding and frees precious graph HBM slots for high-frequency shapes.

### Novel Algorithm: `OptBucket-CUDAGraph` ($O(K N^2)$ Exact DP + Eager Tail Fallback)

Given sorted distinct shapes $x_1 < \dots < x_N$ with probabilities $p_i$ and strict HBM cap $K = \min(K_{\text{req}}, \lfloor M_{\text{graph}} / m_{\text{graph}} \rfloor)$, `OptBucket-CUDAGraph` minimizes exact expected step latency:

$$\min_{\substack{\mathcal{B} \subseteq \{x_1, \dots, x_N\} \\ |\mathcal{B}| \le K}} \sum_{i=1}^{N} p_i \cdot \min\Big(T_{\text{eager}}(x_i), \; \min_{b \in \mathcal{B},\, b \ge x_i} T_{\text{graph}}(b)\Big)$$

Because $T_{\text{graph}}(b)$ is strictly increasing in $b$, the optimal covering bucket for $x_i$ is always the smallest $b \in \mathcal{B}$ with $b \ge x_i$. Precomputing segment costs $\text{seg}(\ell, j) = \sum_{i=\ell+1}^{j} p_i \min(T_{\text{eager}}(x_i), T_{\text{graph}}(x_j))$ in $O(N^2)$ and suffix eager tail costs $\text{tail}(j) = \sum_{i>j} p_i T_{\text{eager}}(x_i)$ in $O(N)$ yields the exact DP recurrence in $O(K N^2)$ time (<1.5 ms on CPU for $N=64, K=16$):

$$DP[k][j] = \min_{k-1 \le \ell < j} \big(DP[k-1][\ell] + \text{seg}(\ell, j)\big), \qquad \text{OPT}(K) = \min\Big(\text{Eager}, \min_{1 \le k \le K} \min_{k \le j \le N} (DP[k][j] + \text{tail}(j))\Big)$$

## 2. Headline Quantitative Results (H100 SXM5 80GB TP=4, $M_{\text{graph}}=4096\text{ MB}, K_{\max}=16$)

| Workload | Policy | Mean Latency ($\mu$s) | Padding Waste | Eager Fallback | Graphs $K$ | Graph HBM (MB) | HBM OOM? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Zipfian ($s=1.45, K=8$)** | Eager | 2260.32 | 0.00% | 100.00% | 0 | 0 | No |
| | Linear Uniform | 2123.58 | 81.84% | 0.00% | 8 | 2048 | No |
| | Power-of-2 | 1325.04 | 30.01% | 0.00% | 8 | 2048 | No |
| | Unbounded Per-Shape | 1186.98 | 0.00% | 0.00% | 64 | 16384 | **YES (92.0 GB)** |
| | **`OptBucket-CUDAGraph`** | **1208.90** | **5.03%** | **6.74%** | **8** | **2048** | **No** |
| **Bimodal RAG ($K=8$)** | Eager | 3385.93 | 0.00% | 100.00% | 0 | 0 | No |
| | Linear Uniform | 3784.02 | 32.62% | 0.00% | 8 | 2048 | No |
| | Power-of-2 | 4368.23 | 40.30% | 0.00% | 8 | 2048 | No |
| | Unbounded Per-Shape | 3091.58 | 0.00% | 0.00% | 53 | 13568 | **YES (89.25 GB)** |
| | **`OptBucket-CUDAGraph`** | **3111.68** | **0.90%** | **35.30%** | **8** | **2048** | **No** |
| **Uniform ($K=8$)** | Eager | 5963.26 | 0.00% | 100.00% | 0 | 0 | No |
| | Linear Uniform | 6347.48 | 14.86% | 0.00% | 8 | 2048 | No |
| | Power-of-2 | 7281.54 | 22.27% | 0.00% | 8 | 2048 | No |
| | **`OptBucket-CUDAGraph`** | **5888.10** | **0.00%** | **87.50%** | **8** | **2048** | **No** |
| **Adversarial Peak ($B\in[65,68]$)** | Power-of-2 | 5325.53 | **47.12%** | 0.00% | 8 | 2048 | No |
| | **`OptBucket-CUDAGraph`** | **3219.61** | **0.19%** | **1.80%** | **8** | **2048** | **No** |
| **Small-Batch Decode ($B\in[1,16]$)** | Eager | 2080.00 | 0.00% | 100.00% | 0 | 0 | No |
| | **`OptBucket-CUDAGraph`** | **993.56** | **5.76%** | **0.00%** | **8** | **2048** | **No** |

- **Exactness Parity:** `0.00e+00` $\mu$s max absolute difference and 100% bucket-set match against exhaustive brute-force subset enumeration across $N \in \{12, 14, 16\}, K \in \{3, 4\}$.
- **Machine-Checked Lean 4 Proofs (`proofs.lean`):** 11 main (+2 helper) pure Lean 4 `Init` theorems (0 `Mathlib`, 0 `sorry`, 0 custom `axiom`s) proving HBM budget feasibility, unbounded OOM threshold, Power-of-2 $<2\times$ bound & $50\%$ adversarial peak limit, eager-vs-graph launch crossover, eager tail-fallback dominance, superset monotonicity, and DP optimality/monotonicity in $K$.

## 3. Reproduction Commands

```bash
# 1. Verify pure Lean 4 Init proofs
$HOME/.elan/bin/lean cuda-graph-dynamic-shape-bucketing-optbucket/proofs.lean

# 2. Run full deterministic verification script (<20s CPU, exits 0 on PASS)
python3 cuda-graph-dynamic-shape-bucketing-optbucket/verify.py

# 3. Run pytest unit & parity suite
python3 -m pytest cuda-graph-dynamic-shape-bucketing-optbucket/
```
