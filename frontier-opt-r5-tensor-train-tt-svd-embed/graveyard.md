# Graveyard — Rejected Tensor-Train Designs & Quantitative Failure Modes

All four failure modes below are deterministically reproduced by `sim.probe_graveyard_failures()` and asserted in `verify.py` and `test_tt_svd.py`.

## G1. `[NOT PROMISING]` Naive Materialize-Then-Matvec (`W_dense = reconstruct(cores); y = W_dense @ x`)
- **Failure Mechanism:** Reconstructing the dense $M \times N$ weight matrix before multiplying by $x$ forfeits both the memory-bandwidth win and the algorithmic FLOP reduction of sequential TT core contraction.
- **Measured Breakage (`4096×4096`, `k=6`, `m_i=n_i=4`, `r=4`):**
  - Direct sequential TT-matvec: **1,179,648 MACs** (1,152 parameters, 210.0 µs)
  - Materialize + dense matvec: **16,777,216 MACs** (16,777,216 parameters, 4,637.9 µs) — **14.22× wasted MACs** (plus reconstruction overhead) and **22.09× slower wall-clock**.
- **Formal Counterpart:** `direct_tt_matvec_beats_materialize_4096` in `proofs.lean`.

## G2. `[NOT PROMISING]` Over-Aggressive Rank-1 Truncation (`r = 1`) on Multi-Rank Structured Projections
- **Failure Mechanism:** Collapsing TT-rank to $r=1$ reduces the layer to a single Kronecker product $A_1 \otimes \dots \otimes A_k$, discarding nearly all cross-mode spectral energy.
- **Measured Breakage (`1024×1024`, `k=4`, true TT-rank `6` → truncated `r=1`):**
  - Relative Frobenius error explodes to **97.87%** (`rel_frob_err = 0.9787`, Oseledets tail bound `34.64`).
- **Rule of Thumb:** Choose TT-rank $r$ directly from the Oseledets singular-value energy threshold $\sqrt{\sum_i \varepsilon_i^2} \le \tau \|W\|_F$ rather than hard-coding $r=1$.

## G3. `[NOT PROMISING]` Full-Rank TT-SVD on Unstructured Dense Random Gaussian Matrices
- **Failure Mechanism:** TT-SVD achieves compression only when unfolding ranks decay below the maximal geometric bond dimensions $r_i \ll \min(\prod_{j \le i} p_j, \prod_{j > i} p_j)$. On i.i.d. unstructured Gaussian noise with no rank truncation (`max_rank=None`), bond dimensions saturate at $16 \to 256 \to 16$ and the interior cores store *more* entries than the original dense matrix.
- **Measured Breakage (`256×256`, `k=4`, paired mode `p_i=16`, `max_rank=None`):**
  - Dense parameters: **65,536**
  - Full-rank TT parameters: **131,584** — **2.01× parameter bloat** (negative compression).

## G4. `[NOT PROMISING]` Suboptimal Core Contraction Order (Left-to-Right on Input-Heavy Asymmetric Modes)
- **Failure Mechanism:** Although left-to-right (`ltr`) and right-to-left (`rtl`) sequential TT-matvec are mathematically identical (`1.33e-15` max difference), contracting a mode with $m_i > n_i$ *before* a mode with $m_j < n_j$ inflates the intermediate state tensor by $m_i / n_i$ across every remaining step.
- **Measured Breakage (`1024×1024`, `out_modes=(16,4,4,4)`, `in_modes=(4,4,4,16)`, `r=4`):**
  - Optimal right-to-left (`rtl`, contracts `16 → 4` first): **65,536 MACs**
  - Suboptimal left-to-right (`ltr`, expands `4 → 16` first): **655,360 MACs** — **10.0× exact MAC blowup** for the exact same matvec!
- **Formal Counterpart:** `optimal_contraction_order_beats_bad_order` and `asymmetric_rtl_beats_ltr_16x` in `proofs.lean`.
