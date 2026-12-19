# Graveyard: Rejected & Naive Neural Weight Compression Designs

All failure modes below are quantitatively reproduced by `sim.py` and asserted in `test_compound_weight_codec.py` / `verify.py`.

---

## 1. `[NOT PROMISING]` Naive Dense FP32 Embedding Table Storage
- **Idea:** Store the raw `4096 x 256` embedding table (or LLM `128K x 4096` vocab tables) uncompressed in FP32.
- **Exact Failure Mode (`breaks_at`):**
  Even a modest `4096 x 256` table consumes **`4,194,304` bytes (`4.00 MB`)** — **`359.26x`** larger than the compounded TT-SVD + Golomb-Rice + rANS representation (`11,675` bytes) at only `1.316%` relative Frobenius error. Scaled to a frontier `128K x 4096` embedding table (`2.0 GB` FP32), dense storage exhausts edge/mobile RAM before a single Transformer layer loads.
- **Fix:** Factor the table into 6-mode Tensor-Train cores (`109.96x` immediate parameter collapse) before sparse/entropy coding.

---

## 2. `[NOT PROMISING]` Storing Raw 32-Bit CSR Indices for Sparse TT-Cores
- **Idea:** Store each nonzero TT-core coordinate as a raw `uint32` flat index (4 bytes per nonzero) alongside quantized values.
- **Exact Failure Mode (`breaks_at`):**
  At moderate sparsity (`nnz = 9,317`), raw 32-bit CSR indices consume `37,268` bytes — **MORE than the entire uncompressed FP32 TT-cores (`38,144` bytes)**, bringing total storage to **`46,649` bytes (`89.91x`)** and actually *regressing* compression vs unpruned TT-SVD (`109.96x`)!
- **Fix:** Delta-encode sorted indices into geometric gaps and bit-pack them with optimal **Golomb-Rice** coding (`k* = 0`), collapsing index + value storage from `46,649` bytes down to **`11,736` bytes (`357.39x`)**.

---

## 3. `[NOT PROMISING]` Prefix-Code Huffman Entropy Coding on Skewed Sources
- **Idea:** Replace rANS with canonical Huffman coding for quantized weights or sparse bitmasks.
- **Exact Failure Mode (`breaks_at`):**
  Huffman assigns an integer number of bits ($\ge 1$) to every symbol, hitting a hard **`1.00` bit/symbol floor** regardless of skew. On a skewed Bernoulli(`p = 0.85`) source (`sim.py` probe), Shannon entropy is **`0.6162` bits/symbol** — Huffman wastes **`+0.3838` bits/symbol (`+62%` overhead)**, whereas streaming rANS achieves **`0.6176` bits/symbol** (`+0.0014` overhead!).
- **Fix:** Use streaming byte-renormalizing **rANS**, which encodes fractional bits per symbol within `< 0.02` bits/symbol of $H(p)$.

---

## 4. `[NOT PROMISING]` Global Single-Scale Quantization Across Unbalanced TT-Cores
- **Idea:** Concatenate all 6 TT-cores and apply a single global `max_abs` quantization scale to save 20 bytes of per-core scale metadata.
- **Exact Failure Mode (`breaks_at`):**
  Oseledets TT-SVD places unit-norm orthonormal singular vectors in cores $G_0 \dots G_4$ (`~0.1` scale) and all singular-value energy $S V^\top$ in the final core $G_5$ (`~10–100x` larger). A single global scale quantizes $G_0 \dots G_4$ to **exact zero**, causing **`100.000%` relative Frobenius reconstruction failure**!
- **Fix:** Store one `float32` scale per core (only `24` bytes total for 6 cores), dropping reconstruction error from `100%` to **`1.316%`**.
