# `frontier-opt-r7-simhash-lsh-asymmetric-mips`: Shrivastava-Li Asymmetric LSH (ALSH) for Sublinear MIPS + SimHash

Pure fundamental algorithmic optimization reducing Maximum Inner Product Search ($\arg\max_i \langle q, k_i \rangle$) to sublinear angular/L2 Locality-Sensitive Hashing ($O(N^\rho d)$) via **Shrivastava-Li Asymmetric Padding** (`Sign-ALSH` & `L2-ALSH`) + **Multi-Table Random-Hyperplane SimHash LSH**.

## Asymmetric Transforms (`sim.py`)
- **Sign-ALSH:** $P(k) = [k;\; \tfrac{1}{2} - \|k\|^2;\; \dots;\; \tfrac{1}{2} - \|k\|^{2^m}]$, $Q(q) = [q;\; 0;\; \dots;\; 0]$ (after scaling $\max_i \|k_i\| = U < 1$). Preserves $\langle P(k), Q(q) \rangle = \langle k, q \rangle$ identically while equalizing norms via $\|P(k)\|^2 = \frac{m}{4} + \|k\|^{2^{m+1}} \to \frac{m}{4}$.
- **L2-ALSH:** $P_{L2}(k) = [k;\; \|k\|^2;\; \dots;\; \|k\|^{2^m}]$, $Q_{L2}(q) = [q;\; \tfrac{1}{2};\; \dots;\; \tfrac{1}{2}]$, yielding $\|P_{L2}(k) - Q_{L2}(q)\|^2 = 1 + \frac{m}{4} - 2 \langle k, q \rangle + \|k\|^{2^{m+1}}$.

## Machine-Checked Lean 4 Theorem Inventory (`proofs.lean`, Pure `Init` Only)
12 theorems (10 core + 2 auxiliary list dot-product lemmas) verified with `/home/spark/.elan/bin/lean proofs.lean` (0 `Mathlib`, 0 `sorry`, 0 custom `axiom`):
1. `dotList_zeros` — Auxiliary lemma: dot product with zero-padding is `0`.
2. `dotList_append` — Auxiliary lemma: dot product distributes over equal-length list concatenation.
3. `sign_alsh_inner_product_preservation` — Exact $\langle P(k), Q(q) \rangle = \langle k, q \rangle$ for arbitrary padding lists.
4. `alsh_telescoping_step` — Algebraic step $4x + (1 - 2x)^2 = 1 + 4x^2$.
5. `alsh_norm_equalization_telescoping` — Inductive proof of $\|P(k)\|^2 = m/4 + \|k\|^{2^{m+1}}$ for all $m \in \mathbb{N}$.
6. `alsh_residual_strict_contraction` — Strict contraction $a^2 < a b$ for $0 < a < b$ ($\|k\| < 1$).
7. `alsh_l2_distance_mips_monotonicity` — Equalized-norm MIPS-to-L2 distance strict monotonicity.
8. `cosine_lsh_fails_mips_counterexample` — Constructive proof that naive Cosine LSH fails MIPS on varying-norm keys.
9. `hamming_symmetric` — Symmetry of SimHash Hamming distance.
10. `hamming_self_zero` — Zero self-distance for identical SimHash signatures.
11. `lsh_and_signature_monotone` — Monotonicity of $k$-bit AND-signature collision probability $p^k$.
12. `lsh_multitable_or_amplification_monotone` — Monotonicity of multi-table OR-amplification $1 - (1 - q)^L$.

## Verified Empirical Metrics (`sim.py`, `N = 8,192` keys, `d = 64`, `Q = 40` queries, `top-10`)
- **Identities (`m = 3, U = 0.83`):** `<P(k), Q(q)>` max error = **`9.99e-16`**, telescoping `||P(k)||^2` formula error = **`2.22e-16`**, key norm CV collapses **`253×`** (`0.657 -> 0.0026`).

| Method | Bits (`b`) | Tables (`L`) | Recall@10 | Keys Scanned | Scan Reduction | Total Query (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Brute-Force Exact | — | — | `100.00%` | `100.00%` | `1.00×` | `5.278` |
| Naive Cosine LSH | 9 | 24 | **`0.00%`** | `6.26%` | `15.97×` | `7.463` |
| Sign-ALSH SimHash | 8 | 12 | `83.75%` | `5.92%` | `16.88×` | `7.101` |
| **Sign-ALSH SimHash** | **9** | **24** | **`98.00%`** | **`5.80%`** | **`17.24×`** | **`4.122`** |
| **Sign-ALSH SimHash** | **10** | **48** | **`100.00%`** | **`3.01%`** | **`33.19×`** | `14.676` |

## Reproduction
```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 -m pytest -q
python3 verify.py
```
