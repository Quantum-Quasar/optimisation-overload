# Fused Sorting-Free Top-$p$ + XGrammar Bitmask Sampling

**Problem 2** from `docs/AI Compute Optimization Audit.md` (Section 8): fusing XGrammar's packed bitmask application directly into a sorting-free Dual-Pivot Top-$p$ sampling kernel to eliminate extra HBM passes over $128\text{K}\text{--}256\text{K}$ vocabulary logits and avoid $O(V \log V)$ sorting.

## Files

- `fused_topp_mask_triton.py` — Triton GPU kernel (`_fused_mask_topp_kernel`, `fused_topp_mask_sample`) + CPU-runnable analytical HBM byte-traffic and GPU roofline latency model (`estimate_hbm_traffic`, `project_gpu_latency_us`).
- `verify_and_bench.py` — CPU verification & simulation harness testing exact FP64 parity ($\text{TVD} = 0$, exact support & probability mass), adversarial edge cases, Monte Carlo $\chi^2$ parity, pivot iteration counts, tile-skip rates, and HBM savings across $V \in \{32\text{K}, 128\text{K}, 256\text{K}\}$, $p \in \{0.5, 0.9, 0.99\}$, and mask sparsity $1\%\text{--}99\%$.
- `benchmark_results.json` — Structured output from the latest `verify_and_bench.py` run.

---

## 1. Exact Mathematical Algorithm

Given per-row logits $\mathbf{z} \in \mathbb{R}^V$, temperature $T > 0$, nucleus threshold $p \in (0, 1]$, and packed XGrammar bitmask $\mathbf{M} \in \{\text{uint32}\}^{\lceil V/32 \rceil}$, let the valid token set be $\mathcal{A} = \{i : (\mathbf{M}[\lfloor i/32 \rfloor] \gg (i \bmod 32)) \mathbin{\&} 1 = 1\}$.

Define the exact masked softmax distribution:
$$m^* = \max_{i \in \mathcal{A}} \frac{z_i}{T}, \qquad Z = \sum_{i \in \mathcal{A}} \exp\!\left(\frac{z_i}{T} - m^*\right), \qquad q_i = \begin{cases} \exp(z_i/T - m^*)/Z & i \in \mathcal{A}, \\ 0 & i \notin \mathcal{A}. \end{cases}$$

The tie-invariant exact Top-$p$ nucleus is $\mathcal{S}_p = \{i \in \mathcal{A} : q_i \ge \tau^*\}$, where $\tau^* = \max\{t \in \{q_i\}_{i \in \mathcal{A}} : \sum_{i \in \mathcal{A},\, q_i \ge t} q_i \ge p\}$, with renormalized distribution $\tilde{q}_i = q_i / \sum_{j \in \mathcal{S}_p} q_j$ for $i \in \mathcal{S}_p$.

### Exact Rejection Criterion ($\text{TVD} = 0$)

For any valid token $c \in \mathcal{A}$ with scaled logit $\theta_P = z_c / T$:
$$c \in \mathcal{S}_p \iff \sum_{i \in \mathcal{A}:\, z_i/T > \theta_P} \exp\!\left(\frac{z_i}{T} - m^*\right) < p \cdot Z.$$

**Proof:** If $c \in \mathcal{S}_p$, then $q_c \ge \tau^*$, so the strictly higher threshold $t' = \min\{q_i : q_i > q_c\} > \tau^*$ must satisfy $\sum_{q_i \ge t'} q_i < p$ by maximality of $\tau^*$. Conversely, if $q_c < \tau^*$, then $\mathcal{S}_p \subseteq \{i \in \mathcal{A} : q_i > q_c\}$, forcing $\sum_{q_i > q_c} q_i \ge \sum_{i \in \mathcal{S}_p} q_i \ge p$. $\square$

### Two-Stage Fused Kernel (No Sort, Zero Intermediate HBM Writes)

1. **Pass 1 — Fused Masked Online Softmax + Gumbel-Max Proposal + `tile_max` Recording:**
   - Streams tiles of `BLOCK_SIZE = 1024` tokens ($32$ `uint32` mask words = $128\text{ B}$).
   - Loads the $32$ bitmask words first; if all words are zero, skips the HBM logit load entirely.
   - Computes exact $m^*$, $Z$, `argmax_id`, `argmax_count` (tie count at $m^*$), and stores per-tile maximum valid logit `tile_max[t]` ($1\text{ KB/row}$ for $V=256\text{K}$, L1/L2-resident).
   - Simultaneously draws an exact candidate $c_0 = \arg\max_{i \in \mathcal{A}} (z_i/T + g_i^{(0)})$ using Philox Gumbel noise $g_i^{(0)} \sim \text{Gumbel}(0,1)$, which requires **no prior knowledge of $m^*$ or $Z$**.
   - **Tie-Safe 1-Pass Early Exits ($\text{TVD} = 0$):**
     - $p \ge 1.0 \implies$ return $c_0$.
     - $1/Z \ge p$ **and** `argmax_count == 1` $\implies \mathcal{S}_p = \{\text{argmax}\}$ uniquely; return `argmax_id`.
     - $z_{c_0}/T \ge m^* \implies S_{> m^*} = 0 < p \cdot Z$ (and $c_0$ is uniformly distributed over any argmax ties); return $c_0$.
2. **Pass 2+ — Pipelined Dual-Pivot Rejection Verification + `tile_max` Pruning:**
   - Maintains upper bracket $\theta_H$ (initially $m^*$) and candidate pivot $\theta_P = z_{c_{r-1}}/T$, plus a midpoint probe pivot $\theta_Q = \frac{1}{2}(\theta_P + \theta_H)$.
   - **Skips any tile $t$ with `tile_max[t] <= theta_P`** without touching HBM.
   - In a single pass over surviving tiles, computes $S_{> \theta_P}$, $S_{> \theta_Q}$, and independent Gumbel-Max candidates $c_P$ on $\{z_i/T > \theta_P\}$ and $c_Q$ on $\{z_i/T > \theta_Q\}$.
   - If $S_{> \theta_P} < p \cdot Z$: **accept $c_{r-1}$** (conditioned on acceptance from a superset of $\mathcal{S}_p$, $\Pr(c_{r-1} = i \mid \text{accept}) = \tilde{q}_i$, so $\text{TVD} = 0$).
   - Else if $S_{> \theta_Q} \ge p \cdot Z$: jump directly past $\theta_Q$ ($c_r \leftarrow c_Q, \theta_P \leftarrow z_{c_Q}/T$).
   - Else: narrow bracket ($c_r \leftarrow c_P, \theta_P \leftarrow z_{c_P}/T, \theta_H \leftarrow \theta_Q$).
   - Expected extra rejection rounds are bounded by $\le \ln(1/p)$ (accelerated further by the $\theta_Q$ jump).

---

## 2. Warp-Divergence Mitigation Across $1\%\text{--}99\%$ Sparsity

Extreme bitmask sparsity creates two competing hazards: **intra-warp branch divergence** around $50\%$ sparsity and **wasted HBM bandwidth** at $90\%\text{--}99\%$ sparsity. The kernel mitigates both:

1. **Branchless Predication (`tl.where`):** Mixed tiles never branch per-token on `is_valid`; masked lanes receive $-\infty$ (logits) and $0.0$ (exponentials) in lockstep (**0% intra-warp divergence**).
2. **CTA-Uniform Bitmask Early-Out:** Loading `32` `uint32` words ($128\text{ B}$) and checking `tl.max(mask_words != 0)` is uniform across the entire threadblock—skipping $2\text{--}4\text{ KB}$ logit loads on empty tiles with **0% warp divergence**.
3. **Pass 2+ `tile_max[t]` Pruning:** Storing $1\text{ KB/row}$ of per-tile maxima lets Pass 2+ skip $40\%\text{--}94\%$ of vocabulary tiles uniformly at tile granularity without touching HBM logits or bitmasks.

---

## 3. Verified Results (`verify_and_bench.py`)

Reproduce locally:
```bash
python3 fused_topp_mask_triton.py
python3 verify_and_bench.py
```

### Correctness Gates (All Passed)

| Suite | Scope | Result |
| :--- | :--- | :--- |
| **Deterministic FP64 Parity Matrix** | $72$ configs: $V \in \{32\text{K}, 128\text{K}, 256\text{K}\} \times p \in \{0.5, 0.9, 0.99\} \times \text{sparsity} \in \{1\%, 50\%, 90\%, 99\%\} \times \{\text{clustered}, \text{uniform}\}$ | **72/72 PASS**, 100% exact support match, max $\text{TVD} = 2.72 \times 10^{-16}$, max mass error $= 8.88 \times 10^{-16}$ |
| **Stochastic Containment Matrix** | $1{,}080$ independent draws across full matrix | **1,080/1,080 PASS** (0 masked or out-of-nucleus tokens) |
| **Monte Carlo $\chi^2$ Parity** | $N = 50{,}000$ draws, $|\mathcal{S}_p| = 7$, $p = 0.85$ | **PASS**: empirical $\text{TVD} = 0.00258$ (below finite-sample floor $0.00410$), $\chi^2 = 2.28$ ($\text{dof}=6, z = -1.07$) |
| **Adversarial Edge Cases** | 2-way argmax tie ($p=0.5$), 5-way boundary tie ($p=0.6$), single valid token, all-masked row, logits $\pm 500$ ($T=0.7$), all-equal flat logits | **6/6 PASS** ($\text{TVD} = 0.00$; 2-way tie split $1963/2037$ over $4{,}000$ draws) |

### Representative Matrix & HBM Traffic Results (BF16 Logits, $s = 2\text{ B}$)

Unfused baseline = XGrammar in-place mask ($2sV + V/8$) + Softmax ($sV + 4V$) + FlashInfer Top-$p$ ($4V$, assuming L2 hit) $= 14.125V$ bytes/row ($1808\text{ KB}$ at $V=128\text{K}$, $3616\text{ KB}$ at $V=256\text{K}$).

| $V$ | $p$ | Sparsity | Pattern | Avg Rounds | 1-Pass Exit | Pass 1 Tile Reads | Pass 2+ Tile Reads | Unfused KB | Fused KB | HBM Cut |
| ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32K | 0.90 | 1% | clustered | 1.07 | 93% | 100.0% | 6.5% | 452.0 | 72.4 | **6.24×** |
| 32K | 0.90 | 99% | clustered | 1.87 | 27% | 69.6% | 17.9% | 452.0 | 60.7 | **7.44×** |
| 128K | 0.50 | 90% | clustered | 2.20 | 13% | 100.0% | 43.1% | 1808.0 | 389.2 | **4.65×** |
| 128K | 0.90 | 90% | clustered | 1.73 | 27% | 100.0% | 23.9% | 1808.0 | 336.9 | **5.37×** |
| 128K | 0.90 | 99% | clustered | 1.67 | 40% | 69.7% | 11.8% | 1808.0 | 226.4 | **7.99×** |
| 128K | 0.99 | 99% | uniform | 1.87 | 13% | 100.0% | 33.3% | 1808.0 | 362.7 | **4.99×** |
| 256K | 0.50 | 50% | clustered | 2.60 | 27% | 100.0% | 94.3% | 3616.0 | 1056.8 | **3.42×** |
| 256K | 0.90 | 90% | clustered | 1.87 | 20% | 100.0% | 41.0% | 3616.0 | 766.8 | **4.72×** |
| 256K | 0.99 | 99% | clustered | 1.93 | 13% | 66.7% | 10.0% | 3616.0 | 427.6 | **8.46×** |

**Worst-Case High-Entropy Flat Logit Stress Test ($V = 128\text{K}$, 50% uniform mask):**
- $p = 0.50$: avg `2.83` rounds (max `5`), Pass 2+ tile reads `177.4%` $\implies$ **$2.40\times$** HBM reduction.
- $p = 0.90$: avg `2.13` rounds (max `3`), Pass 2+ tile reads `112.2%` $\implies$ **$3.13\times$** HBM reduction.
- $p = 0.99$: avg `2.00` rounds (max `2`), Pass 2+ tile reads `98.2%` $\implies$ **$3.35\times$** HBM reduction.

### Projected Roofline Latency ($V = 128\text{K}$, BF16, $p = 0.9$, $4\ \mu\text{s}$ launch overhead/kernel)

| GPU (HBM BW) | Sparsity (Clustered) | $B = 1$ (Unf $\to$ Fus) | $B = 8$ | $B = 32$ | $B = 64$ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **H100 SXM5** ($3.35\text{ TB/s}$) | 90% ($5.37\times$ HBM cut) | $12.55 \to 4.10\ \mu\text{s}$ (**-67.3%**) | $16.42 \to 4.82\ \mu\text{s}$ (**-70.6%**) | $29.68 \to 7.30\ \mu\text{s}$ (**-75.4%**) | $47.37 \to 10.59\ \mu\text{s}$ (**-77.6%**) |
| **H100 SXM5** ($3.35\text{ TB/s}$) | 99% ($7.99\times$ HBM cut) | $12.55 \to 4.07\ \mu\text{s}$ (**-67.6%**) | $16.42 \to 4.55\ \mu\text{s}$ (**-72.3%**) | $29.68 \to 6.21\ \mu\text{s}$ (**-79.1%**) | $47.37 \to 8.43\ \mu\text{s}$ (**-82.2%**) |
| **RTX 4090** ($1.008\text{ TB/s}$) | 90% ($5.37\times$ HBM cut) | $13.84 \to 4.34\ \mu\text{s}$ (**-68.6%**) | $26.69 \to 6.74\ \mu\text{s}$ (**-74.8%**) | $70.77 \to 14.95\ \mu\text{s}$ (**-78.9%**) | $129.55 \to 25.90\ \mu\text{s}$ (**-80.0%**) |
| **RTX 4090** ($1.008\text{ TB/s}$) | 99% ($7.99\times$ HBM cut) | $13.84 \to 4.23\ \mu\text{s}$ (**-69.4%**) | $26.69 \to 5.84\ \mu\text{s}$ (**-78.1%**) | $70.77 \to 11.36\ \mu\text{s}$ (**-83.9%**) | $129.55 \to 18.72\ \mu\text{s}$ (**-85.5%**) |

---

## 4. Failure-Mode & Falsification Analysis

1. **Coarse Tile Early-Out Dilution Under Scattered Sparsity:** At `BLOCK_SIZE = 1024`, even $1\%$ scattered valid tokens across $V=256\text{K}$ puts $\sim 1$ valid token per tile, dropping Pass-1 skip rate to $0\%$ under uniform masks and $\sim 33\%$ under 99% clustered masks with a 10% scattered tail. The kernel still wins $3.4\times\text{--}8.5\times$ via fusion + `tile_max` pruning, but Pass-1 skipping leaves bandwidth on the table.
2. **Low-$p$ High-Entropy Tail Latency:** On flat distributions at $p = 0.5$, rejection sampling can take up to $5$ rounds (`177%` Pass 2+ tile reads), cutting HBM savings to $2.40\times$ (still well above $1\times$, but higher tail variance).
3. **FP32 vs. FP64 Boundary Reassociation:** In FP32/BF16 GPU execution, floating-point summation order in $S_{> \theta_P}$ can differ by $O(10^{-7})$ from FP64; a token sitting within $10^{-7}$ of $p \cdot Z$ could flip accept/reject compared to FP64.
4. **Simulation Scope Caveat:** This environment is CPU-only (`HAS_TRITON = False`); wall-clock GPU latencies above are first-order roofline projections, not Nsight Compute measurements. Real GPU profiling is required to measure SFU (`exp`/`log`) throughput vs. HBM bandwidth saturation and Philox RNG register pressure.

---

## 5. Concrete Ideas for Loop 2

1. **Sub-Tile (128-Token / Warp-Level) Bitmask Early-Out + SRAM Compaction Fast-Path:** Drop the bitmask zero-check from `1024` tokens ($32$ words) to `128` tokens ($4$ words = $16\text{ B}$, still 100% warp-uniform) to raise Pass-1 skip rate from $\sim 33\%$ to $>90\%$ at $99\%$ sparsity. Additionally, when `valid_count <= 512` (common in strict JSON grammar states), compact `(token_id, logit)` into $4\text{ KB}$ of shared memory during Pass 1 so Pass 2+ executes with **0 HBM bytes**.
2. **Fused Top-$k$ + Top-$p$ + Min-$p$ + Repetition Penalty + XGrammar Bitmask:** Extend the same 1-pass online softmax + `tile_max` kernel to support `min_p` (zero extra passes—just tighten $\theta_L \leftarrow \max(\theta_L, m^* + \ln(\text{min\_p}))$ at the end of Pass 1!) and `top_k` simultaneously.
3. **Real GPU Nsight Compute Profiling & Multi-CTA Split-$V$ for Batch-1:** At $B = 1$, a single CTA per row underutilizes H100's 132 SMs; splitting $V = 256\text{K}$ across $8\text{--}16$ cooperative CTAs (using a tiny cross-CTA reduction buffer) will saturate H100's $3.35\text{ TB/s}$ HBM bandwidth at $B = 1\text{--}4$ and validate the roofline model on real silicon.
