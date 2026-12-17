# Fused Sorting-Free Top-$p$ + XGrammar Bitmask Sampling

**Problem 2** from `docs/AI Compute Optimization Audit.md` (Section 8): fusing XGrammar's packed bitmask application directly into a sorting-free Top-$p$ sampling kernel to eliminate extra HBM passes over $128\text{K}\text{--}256\text{K}$ vocabulary logits and avoid $O(V \log V)$ sorting.

## Repository Contents

- `fused_topp_mask_triton.py` — **Loop 1** Triton GPU kernel (`_fused_mask_topp_kernel`, `fused_topp_mask_sample`) + CPU-runnable analytical HBM byte-traffic & roofline latency model.
- `verify_and_bench.py` + `benchmark_results.json` — **Loop 1** CPU exactness parity ($\text{TVD} = 0$), adversarial tie/edge-case tests, Monte Carlo $\chi^2$ check, and $V \times p \times \text{sparsity}$ sweep.
- `loop2_pathways_triton.py` — **Loop 2** Triton GPU kernels for Pathways A, B, C, and D + SM-occupancy-aware Multi-CTA Split-$V$ roofline model (`project_splitv_latency_us`).
- `verify_and_bench_loop2.py` + `loop2_benchmark_results.json` — **Loop 2** CPU verification ($\text{TVD} = 0$) and comparative benchmark suite across all 4 pathways.

Reproduce all Loop 1 & Loop 2 results locally:
```bash
python3 verify_and_bench.py
python3 verify_and_bench_loop2.py
```

---

## 1. Loop 1 Foundation: Exact Fused Dual-Pivot Sampling ($\text{TVD} = 0$)

Given logits $\mathbf{z} \in \mathbb{R}^V$, temperature $T > 0$, nucleus $p \in (0, 1]$, and packed XGrammar bitmask $\mathbf{M} \in \{\text{uint32}\}^{\lceil V/32 \rceil}$ defining valid set $\mathcal{A}$, let $q_i = \exp(z_i/T - m^*)/Z$ for $i \in \mathcal{A}$ ($0$ otherwise), and $\mathcal{S}_p = \{i \in \mathcal{A} : q_i \ge \tau^*\}$ where $\tau^* = \max\{t : \sum_{q_i \ge t} q_i \ge p\}$.

**Exact Rejection Theorem:** For any $c \in \mathcal{A}$ with $\theta_P = z_c/T$,
$$c \in \mathcal{S}_p \iff \sum_{i \in \mathcal{A}:\, z_i/T > \theta_P} \exp(z_i/T - m^*) < p \cdot Z.$$

**Loop 1 Kernel:**
1. **Pass 1:** CTA-uniform bitmask tile early-out (`BLOCK_SIZE = 1024`), branchless predication (`tl.where`, 0% intra-warp divergence), online softmax $(m^*, Z)$, tie-safe `argmax_count` 1-pass early exit, simultaneous Philox Gumbel-Max candidate $c_0 \sim q$, and L1/L2-resident `tile_max[t]` ($1\text{ KB/row}$ at $V=256\text{K}$).
2. **Pass 2+:** Dual-pivot rejection verification ($\theta_P, \theta_Q = \frac{1}{2}(\theta_P + \theta_H)$) skipping all tiles with `tile_max[t] <= theta_P`.

**Loop 1 Verified Baseline:**
- **72/72 deterministic FP64 parity checks PASS** ($V \in \{32\text{K}, 128\text{K}, 256\text{K}\}$, $p \in \{0.5, 0.9, 0.99\}$, sparsity $1\%\text{--}99\%$): 100% exact support match, max $\text{TVD} = 2.72 \times 10^{-16}$, max mass error $= 8.88 \times 10^{-16}$.
- **1,080/1,080 stochastic containment + 6/6 adversarial edge cases + 50K-draw Monte Carlo $\chi^2 = 2.28$ ($z=-1.07$) PASS**.
- **$3.42\times\text{--}8.46\times$ BF16 HBM reduction** vs. unfused XGrammar + Softmax + FlashInfer ($14.125V\text{ B/row}$), and $2.40\times\text{--}3.35\times$ on flat high-entropy logits.

---

## 2. Loop 2 Deep Research: Four Competing Optimization Pathways

### Pathway A: Warp-Granularity 128-Token Early-Out + SRAM Compaction Fast-Path
- **Mechanism:** Drops bitmask early-out granularity from `1024` tokens ($32$ words) to `128` tokens ($4$ `uint32` words = $16\text{ B}$, still 100% warp-uniform) and compacts `(tok_id, z)` into an $8\text{ KB}$ SRAM buffer (`K_SRAM = 1024`) during Pass 1 whenever $|\mathcal{A}| \le 1024$, eliminating Pass 2+ HBM reads completely.
- **Verified Results ($V = 128\text{K}$, BF16, $p = 0.9$, 0 out-of-nucleus tokens):**

| Sparsity | Pattern | SubTile | Pass-1 Skip | SRAM Hit | Pass-2+ HBM | Fused KB | vs. Unfused ($1808\text{ KB}$) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 50.0% | clustered | 1024 / **128** / 64 | 0.0% / **0.1%** / 2.3% | 0% | 42.0% / **14.8%** / 35.5% | 386.1 / **312.1** / 362.6 | 4.68× / **5.79×** / 4.99× |
| 90.0% | clustered | 1024 / **128** / 64 | 0.0% / **25.2%** / 47.6% | 0% | 37.3% / **11.9%** / 12.7% | 373.4 / **240.0** / 184.8 | 4.84× / **7.53×** / 9.78× |
| 95.0% | clustered | 1024 / **128** / 64 | 0.5% / **49.9%** / 68.9% | 0% | 30.5% / **7.6%** / 4.2% | 353.9 / **165.0** / 107.0 | 5.11× / **10.95×** / 16.89× |
| 99.0% | clustered | 1024 / **128** / 64 | 31.7% / **85.6%** / 92.2% | 0% | 22.1% / **2.1%** / 0.5% | 250.9 / **58.7** / 37.5 | 7.20× / **30.82×** / 48.22× |
| 99.5% | clustered | 1024 / **128** / 64 | 55.3% / **92.6%** / 96.0% | **100%** | **0.0%** | 130.4 / **35.0** / 26.2 | 13.87× / **51.58×** / 69.01× |
| 99.9% | clustered | 1024 / **128** / 64 | 88.7% / **98.5%** / 99.2% | **100%** | **0.0%** | 45.0 / **19.9** / 18.1 | 40.18× / **90.74×** / 99.82× |
| 99.5% | uniform | 1024 / **128** / 64 | 0.6% / **52.5%** / 72.6% | **100%** | **0.0%** | 270.4 / **137.5** / 86.2 | 6.69× / **13.15×** / 20.97× |

- **Takeaway:** `SUBTILE = 128` is the Pareto sweet spot—4.28× less HBM traffic than Loop 1 at 99% clustered sparsity (`30.82×` vs `7.20×`) and `0.0%` Pass-2+ HBM reads at $\ge 99.5\%$ sparsity, while avoiding the metadata doubling of `SUBTILE = 64`.

---

### Pathway B: 16-Bin Shift-Invariant Online Log-Histogram + Multi-CTA Split-$V$
- **Exact Shift-Invariant Online Log-Histogram ($\text{TVD} = 0$):**
  - Anchors $K=16$ bins of width $\Delta$ at $\hat{m} = \Delta \lceil m/\Delta \rceil$. Whenever $\hat{m}$ increases by $d$ bins during Pass 1, existing bins shift right by $d$ slots and rescale by $e^{-d\Delta}$—producing the **exact** offline histogram + per-bin Gumbel-Max winners `(bin_bg[b], bin_cid[b])` in Pass 1.
  - Because boundary bin $b^* = \min\{b : \sum_{j \le b} H[j] \ge p \cdot Z\}$ depends **only** on deterministic logits (independent of Gumbel noise $g^{(0)}$), $c_{\text{sub}} = \arg\max_{b \le b^*} \text{bin\_bg}[b]$ is an **exact** draw from $\mathcal{U}_{\text{hist}} = \bigcup_{b \le b^*} B_b \supseteq \mathcal{S}_p$.
  - **1-Pass Exact Acceptance:** Whenever $c_{\text{sub}}$ lands in bins $0 \dots b^*-1$ (strictly above $b^*$), $c_{\text{sub}} \in \mathcal{S}_p$ is **provably guaranteed** and accepted in **1 single HBM pass**!
  - **Verified Exactness:** $N = 30{,}000$ Monte Carlo draws $\implies \text{TVD} = 0.00777$ (floor $0.00529$), $\chi^2 = 9.60$ ($z = +1.04$), **91.4% 1-Pass Exit** (`1.09` avg rounds).

- **Pivot Strategy Shootout ($V = 128\text{K}$, BF16, 50% uniform mask):**

| Regime | $p$ | Method | Avg Rounds | Max Rounds | 1-Pass Exit | Pass-2+ Reads | Fused KB | vs. Unfused |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **flat** | 0.50 | Dual-Pivot (Loop 1) | 2.88 | 5 | 0.0% | 185.8% | 777.3 | 2.33× |
| **flat** | 0.50 | 4-Pivot | 2.72 | 4 | 0.0% | 156.1% | 696.6 | 2.60× |
| **flat** | 0.50 | 8-Bin Online Hist | 1.52 | 2 | 48.0% | 52.0% | 413.4 | 4.37× |
| **flat** | 0.50 | **16-Bin Online Hist** | **1.24** | **2** | **76.0%** | **24.0%** | **337.3** | **5.36×** |
| **flat** | 0.90 | Dual-Pivot (Loop 1) | 2.12 | 3 | 0.0% | 111.8% | 576.2 | 3.14× |
| **flat** | 0.90 | **16-Bin Online Hist** | **1.12** | **2** | **88.0%** | **12.0%** | **304.6** | **5.93×** |
| **flat** | 0.99 | Dual-Pivot (Loop 1) | 2.00 | 2 | 0.0% | 99.6% | 542.9 | 3.33× |
| **flat** | 0.99 | **16-Bin Online Hist** | **1.20** | **2** | **80.0%** | **20.0%** | **326.4** | **5.54×** |
| peaked | 0.50 | Dual-Pivot / **8-Bin Hist** | 2.00 / **1.44** | 3 / 3 | 28% / **60%** | 65.2% / **21.7%** | 449.4 / **330.9** | 4.02× / **5.46×** |

- **Multi-CTA Split-$V$ SM-Occupancy Roofline ($P_{\text{split}} = 16$ for $B \le 8$, $P_{\text{split}} = 4$ for $B = 64$):**

| Config | GPU | $B$ | Unfused | 1-CTA Fused | Split-$V$ (2-Launch) | Split-$V$ (Atomic) | Atomic vs. 1-CTA |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| $V=128\text{K}$ BF16 | H100 SXM5 | 1 | $13.00\ \mu\text{s}$ | $5.75\ \mu\text{s}$ | $5.66\ \mu\text{s}$ | **$4.46\ \mu\text{s}$** | **1.29×** |
| $V=128\text{K}$ BF16 | H100 SXM5 | 64 | $47.37\ \mu\text{s}$ | **$9.71\ \mu\text{s}$** | $11.00\ \mu\text{s}$ | $9.80\ \mu\text{s}$ | 0.99× (disable) |
| $V=128\text{K}$ BF16 | RTX 4090 | 1 | $14.91\ \mu\text{s}$ | $8.69\ \mu\text{s}$ | $5.96\ \mu\text{s}$ | **$4.76\ \mu\text{s}$** | **1.83×** |
| $V=256\text{K}$ FP32 | H100 SXM5 | 1 | $14.86\ \mu\text{s}$ | $10.64\ \mu\text{s}$ | $6.09\ \mu\text{s}$ | **$4.89\ \mu\text{s}$** | **2.18×** |
| $V=256\text{K}$ FP32 | RTX 4090 | 1 | $20.28\ \mu\text{s}$ | $21.77\ \mu\text{s}$ | $7.21\ \mu\text{s}$ | **$6.01\ \mu\text{s}$** | **3.62×** |

---

### Pathway C: Zero-Pass Fusion of Repetition Penalty + Temp + `top_k` + `min_p` + `top_p`
- **Mechanism:** Applies packed `seen_mask` repetition penalty and temperature in registers during Pass 1 while building a 16-bin integer count histogram `C[0..15]`. At the end of Pass 1 (0 extra passes), tightens $\theta_{\text{floor}} = \max(m^* + \ln(\text{min\_p}), \text{bin\_lo}(\text{top\_k}))$, pruning $>94\%$ of vocabulary tiles before Pass 2 SRAM compaction.
- **Verified Results ($V = 128\text{K}$, 90% clustered sparsity, 60 instances across 6 configs):**
  - **100% exact FP64 parity:** exact support & probability mass match, max $\text{TVD} = 2.8 \times 10^{-16}$.
  - Pass-2+ tile reads drop to **`0.53%`** (`min_p=0.10`), **`1.79%`** (`min_p=0.05`), **`2.45%`** (`top_k=50, min_p=0.05`), and **`5.53%`** (`top_k=50, min_p=0`).

---

### Pathway D: Speculative Grammar-Constrained Verification Fusion
- **Mechanism:** Verifies $\gamma$ draft tokens in one fused launch with: (1) $O(1)$ bitmask reject (0 logit reads on illegal drafts), (2) 1-pass online softmax + $S_{> z[d_j]}$ + 16-bin $W_p$ sandwich (`[W_lo, W_hi]`) that resolves exact speculative acceptance/rejection in 1 pass without materializing target probabilities, and (3) early-stop skipping all positions $j > j^*$ on first rejection.
- **Verified Exactness:** $N = 30{,}000$ Monte Carlo draws against exact FP64 target nucleus $\tilde{q}_{\text{target}}$ $\implies \text{TVD} = 0.00609$ (floor $0.00479$), $\chi^2 = 8.31$ ($z = +1.05$), 0 illegal tokens emitted. **99.53% 1-pass resolution** (`11.4%` $O(1)$ mask reject + `88.1%` 1-pass $W_p$ sandwich; only `0.47%` needed Pass-2 $W_p$ refinement).
- **Multi-Step HBM Reduction ($V = 128\text{K}$ BF16 vs. unfused $(\gamma+1) \times 1808\text{ KB}$):**
  - $\gamma = 4$: skips `30.7%–69.3%` of positions $\implies$ **`9.59×–21.68×`** HBM reduction (`8.83 MB` $\to$ `0.41–0.92 MB`).
  - $\gamma = 8$: skips `65.9%–82.2%` of positions $\implies$ **`19.51×–37.39×`** HBM reduction (`15.89 MB` $\to$ `0.43–0.81 MB`).

---

## 3. Falsified / Negative Findings & Failure Modes

1. **Falsified — `4-Pivot` Rejection Sampling:** Doubling interior probes from 2 to 4 barely improves rounds (`2.72` vs `2.88` on flat $p=0.5$, still `0%` 1-pass exit) while doubling Pass-2 register pressure. **Drop `4-Pivot` in favor of the 16-Bin Online Log-Histogram.**
2. **Falsified — Unconditional 2-Launch Split-$V$ at $V=128\text{K}$ BF16:** When fused traffic is already small (`~280 KB/row`), a second kernel launch (`1.5 us`) erases SM-occupancy gains on H100 (`5.66 us` vs `5.75 us` at $B=1$) and causes a **`-13%` regression at $B=64$**. Split-$V$ should only be enabled via **single-launch atomic finalize** when $B \le 8$ (or $V \ge 256\text{K}$ FP32).
3. **Diminishing Returns — `SUBTILE = 64` at Low Sparsity:** Beats `128` at $95\%\text{--}99.9\%$ sparsity, but loses at $50\%$ sparsity (`4.99×` vs `5.79×`) and doubles `tile_max` scratchpad size. Default to `SUBTILE = 128`.
4. **Hardware Validation Pending:** Environment is CPU-only (`HAS_TRITON = False`); GPU latencies are occupancy-aware roofline models pending Nsight Compute verification on H100/RTX 4090.
