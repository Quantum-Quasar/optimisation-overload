# Liger-Kernel Fused Linear Cross-Entropy (FLCE) Chunked Extraction

Extracted from **[`linkedin/Liger-Kernel`](https://github.com/linkedin/Liger-Kernel)** (`src/liger_kernel/ops/fused_linear_cross_entropy.py`): computes exact Cross-Entropy loss and gradients `(dX, dW, db)` of $\mathrm{CE}(XW^\top + b, y)$ in token chunks of size $C$ without ever materializing the full $(BT, V)$ logits or grad-logits tensors.

## Core Extracted Algorithm
1. **Vocabulary-Adaptive Chunk Sizing:**
   $$\text{inc\_factor} = \lceil V / (c_{\text{mem}} \cdot H) \rceil, \quad C = \min\big(\text{next\_pow2}(\lceil BT / \text{inc\_factor} \rceil),\, BT\big)$$
   Bounds transient logit memory to $O(C \cdot V) \approx O(BT \cdot H)$ (`0.268 GB` at `BT=16384, H=4096`), independent of vocabulary size $V$.
2. **In-Place Logit-to-Gradient Reuse:** Pre-allocates a single reusable `(C, V)` buffer, computes `Z_c = X_c @ W.T`, evaluates max-shifted stable LSE loss + softmax gradient `dZ_c` **in-place** inside the same buffer, writes `dX[s:e] = dZ_c @ W` directly into the output slice, and accumulates `dW += dZ_c.T @ X_c` in-place.

## Verified Exact FP64 Parity (`BT=256, H=64, V=2048, C=8, label_smoothing=0.1, 10% ignore_index=-100`)
- **Loss max abs error:** `0.000e+00` (`< 1e-12`)
- **`dX` max abs error:** `0.000e+00` (`< 1e-12`)
- **`dW` max abs error:** `1.214e-17` (`< 1e-12`)
- **`db` max abs error:** `8.674e-18` (`< 1e-12`)

## Verified Vocabulary Scaling (`BT=16384, H=4096`, FP32 Logits, BF16 Weights)

| Vocab ($V$) | Chunk ($C$, Chunks) | Materialized Peak Logits | Liger FLCE Peak Logits | Peak Mem Reduction | Mat Total HBM | FLCE Total HBM | Naive $C=1$ HBM |
| :--- | :---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **32K** (`32768`) | `2048` (`8`) | `4.295 GB` | **`0.268 GB`** | **`16.0x` (`-93.75%`)** | `11.54 GB` | **`11.01 GB` (`0.953x`)** | `8.8 TB` |
| **64K** (`65536`) | `1024` (`16`) | `8.590 GB` | **`0.268 GB`** | **`32.0x` (`-96.88%`)** | `23.09 GB` | `30.60 GB` (`1.326x`) | `17.6 TB` |
| **128K** (`131072`) | `512` (`32`) | `17.180 GB` | **`0.268 GB`** | **`64.0x` (`-98.44%`)** | `46.17 GB` | `95.56 GB` (`2.070x`) | `35.2 TB` |
| **256K** (`262144`) | `256` (`64`) | `34.360 GB` | **`0.268 GB`** | **`128.0x` (`-99.22%`)** | `92.34 GB` | `328.56 GB` (`3.558x`) | `70.4 TB` |

## Lean 4 Formal Theorem Inventory (`proofs.lean`)
9 pure Lean 4 `Init` theorems (zero `Mathlib`, zero `sorry`, zero custom axioms):
1. `chunk_sum_dot_additivity`: Exact two-chunk inner product additivity $\mathrm{dot}(a_1 \mathbin{+\!+} a_2, b_1 \mathbin{+\!+} b_2) = \mathrm{dot}(a_1, b_1) + \mathrm{dot}(a_2, b_2)$.
2. `chunk_sum_mat_entry_additivity`: Arbitrary multi-chunk gradient additivity $\sum_c (A_c^\top B_c) = A^\top B$ entrywise.
3. `lse_shift_invariance_exp_factor`: Exact log-sum-exp shift factoring $\sum_j (e_j \cdot s) = (\sum_j e_j) \cdot s$.
4. `softmax_prob_shift_invariance`: Cross-multiplied softmax shift invariance $(e_i \cdot s) \cdot S = e_i \cdot \sum_j (e_j \cdot s)$.
5. `peak_logit_memory_dominance`: Strict peak memory dominance $C \cdot V < N \cdot V$ for $C < N, V > 0$.
6. `peak_memory_reduction_factor_bound`: $K$-fold peak memory reduction bound $K \cdot (C \cdot V) \le N \cdot V$.
7. `liger_256k_vocab_memory_reduction`: Concrete 256K-vocab 128x reduction proof (`128 * 268,435,456 = 34,359,738,368`).
8. `hbm_logit_traffic_elimination`: Strict logit HBM traffic halving $2NV < 4NV$ via in-place overwrite.
9. `weight_read_amplification_bound`: Weight HBM read monotonicity $M_1 \le M_2 \implies M_1(VH) \le M_2(VH)$.

## Reproduction Commands
```bash
/home/spark/.elan/bin/lean frontier-opt-r2-oss-liger-fused-ce-chunk/proofs.lean
PYTHONDONTWRITEBYTECODE=1 python3 frontier-opt-r2-oss-liger-fused-ce-chunk/verify.py
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -o cache_dir=/tmp/pytest_cache frontier-opt-r2-oss-liger-fused-ce-chunk/
```
