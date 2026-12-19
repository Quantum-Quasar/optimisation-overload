# Falsification Graveyard — `Shrivastava-Li ALSH MIPS + SimHash`

Documented naive MIPS retrieval and hashing designs tested and rejected due to norm-blindness, insufficient norm contraction, or under-amplified bucket recall.

---

## 1. `[NOT PROMISING]` Naive Symmetric Cosine SimHash LSH on Heterogeneous-Norm MIPS
- **Design:** Normalize keys $k_i \mapsto k_i / \|k_i\|$ (or apply scale-invariant SimHash $\text{sign}(r^\top k_i)$ directly without asymmetric padding) and rank by cosine similarity.
- **Theoretical Failure:** Scale-invariant angular hashing is mathematically blind to $\|k_i\|$; a low-norm vector tightly aligned with $q$ strictly beats a high-norm MIPS winner in cosine similarity (`cosine_lsh_fails_mips_counterexample`).
- **Observed Quantitative Failure (`sim.py`, `N = 8192, d = 64`):**
  - At `b = 9, L = 24` (`6.26%` keys scanned), Naive Cosine LSH achieves **`0.00%` Recall@10** vs **`98.00%` Recall@10** for Sign-ALSH SimHash at a *smaller* scan budget (`5.80%` keys scanned).
- **Breaks at:** Any KV-cache or RAG corpus with norm heterogeneity (`norm_cv >= 0.3`).

## 2. `[NOT PROMISING]` Unscaled Asymmetric Padding (`U >= 1.0`)
- **Design:** Apply $P(k) = [k;\; \tfrac{1}{2} - \|k\|^2;\; \tfrac{1}{2} - \|k\|^4;\; \dots]$ without first scaling $\max_i \|k_i\| \le U < 1$.
- **Theoretical Failure:** Violates `alsh_residual_strict_contraction` (`a < b`). When $\|k\| > 1$, the residual term $\|k\|^{2^{m+1}}$ in $\|P(k)\|^2 = m/4 + \|k\|^{2^{m+1}}$ **explodes doubly-exponentially** instead of converging to $m/4$, destroying angular monotonicity and causing FP64 overflow for $\|k\| \ge 4$ at $m = 4$.
- **Breaks at:** Any key with $\|k_i\| \ge 1.0$.

## 3. `[NOT PROMISING]` Under-Amplified Single/Few-Table SimHash (`L <= 4` at `b = 9`)
- **Design:** Use high signature width `b = 9` with too few hash tables (`L = 4`) to minimize index memory.
- **Theoretical Failure:** By `lsh_and_signature_monotone` and `lsh_multitable_or_amplification_monotone`, for a true MIPS neighbor with per-bit collision probability $p \approx 0.80$, $p^9 \approx 0.134$, so $L = 4$ tables yields only $1 - (1 - 0.134)^4 \approx 44\%$ recall (verified in `test_multitable_amplification_increases_recall`), whereas $L = 24$ tables amplifies recall to `98.00%`.
- **Breaks at:** $L < \lceil \ln(1 - \text{target\_recall}) / \ln(1 - p^b) \rceil$.

## 4. `[NOT PROMISING]` Brute-Force Exact `O(N d)` MIPS Scan at Large KV/RAG Scale
- **Design:** Compute full dense `Q @ K.T` over `100%` of keys on every query.
- **Observed Quantitative Failure (`sim.py`, `N = 8192, d = 64`):**
  - Scans `100.0%` of keys (`5.278 ms`), whereas Sign-ALSH SimHash (`b = 9, L = 24`) achieves **`98.00%` Recall@10** while scanning only **`5.80%` of keys** (`17.24×` fewer inner products, `4.122 ms`), and `b = 10, L = 48` achieves **`100.00%` Recall@10** at **`3.01%` scanned** (`33.19×` scan reduction).
- **Breaks at:** Large context lengths ($N \ge 8192$) where HBM memory bandwidth for reading all keys dominates decode latency.
