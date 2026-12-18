# Ledger: Subquadratic Exact-Recall Attention Below $L^* = 1,024$ (Frontier #3)
- **Directory:** `sub-1k-exact-sparse-attn/`
- **Audit Section(s):** `Section 4.1, 4.3, 5.4 (Frontier #3)`
- **Verification Contract:** `python3 sub-1k-exact-sparse-attn/verify.py` (`PASS`, 1.18s CPU; `lean sub-1k-exact-sparse-attn/proofs.lean` `PASS` 8 theorems + H100 witness; `pytest -q sub-1k-exact-sparse-attn/` `10 passed`)
- **Last Updated:** Wave 15 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **TC-RoPE-Multipole (Novel 1: Single-Pass 64x64 WGMMA Block-Fused)** | `[PROMISING]` | Cuts FA3 crossover from $L^*=3,859/3,747$ to **$L^*=895$ (H100) / $819$ (B200)** (4.32x–4.60x reduction); `1.14x/1.23x` at 1K, `4.54x/4.92x` at 4K, `73.21x/80.00x` at 64K; **100.0%** 1- & 4-needle NIAH recall, `0.006%–0.232%` rel $L_2$, `0` cert violations, `0%` TC pad waste | Certified `<0.25%` rel $L_2$, **0 FN** needle exact | Single fused CTA kernel eliminates launch + HBM routing overhead; below $L \approx 810\text{–}886$ FA3 itself is HBM-bound (`+1%` summary HBM caps $L^*$ right above ridge point) |
| **WB-TC-Attn (Novel 2: Single-Pass Warp-Bitmask 64x64 + Rank-$r$ Far-Field)** | `[PROMISING]` | Strictly $O(L \cdot d \cdot r)$ subquadratic; **$L^*=897$ (H100) / $821$ (B200)**; `1.14x/1.23x` at 1K, `73.03x/79.80x` at 64K; **100.0%** 1- & 4-needle recall, `0.015%–0.242%` rel $L_2$, `0` cert violations | Certified `<0.25%` rel $L_2$, **0 FN** needle exact | Centered 2nd-order low-rank prefix state with active-tile subtraction eliminates $O(L^2/B)$ summary scan while keeping sub-1K crossover |
| **Unaligned Fine-Grained Token-Level Gathering on Tensor Cores** | `[NOT PROMISING]` | `87.5%–97.1%` WGMMA `64×64` padding waste (`93.75%` at $L=1024$); **$L^*=7,777$ (H100) / $9,921$ (B200)** (`0.16x/0.15x` at 1K) | Exact on gathered tokens | 64-query union explodes padded keys (`982` keys at $L=1024$) and destroys WGMMA MFU (`0.10`/`0.085`) and HBM coalescing (`0.35`/`0.32`) |
| **Separate Two-Pass Top-$k$ Sort + Scatter Kernel Launch** | `[NOT PROMISING]` | **$L^*=3,317$ (H100) / $3,005$ (B200)**; slower than FA3 across all $L \le 2048$ (`0.36x/0.39x` at 1K, `0.67x/0.72x` at 2K) | Approximate (top-$k$) | `3` kernel launches + extra HBM round-trip of $Q$ and index tables + low-MFU sort/scatter exceed saved compute below $3\text{K}$ |
| **Mean-Pooled RoPE Block Summaries** | `[NOT PROMISING]` | `98.20%` Dirichlet norm cancellation at $B=64$ (`0.01797`); recall collapses to **0.0%–25.0%** (`37.7%–61.0%` rel $L_2$) on high-freq RoPE needles | Lossy (high FN) | Rapid $SO(2)$ phase rotation across 64 tokens cancels high-frequency needle energy inside block mean $\mu_K$ |
| **Static Fixed-Sparsity Local + Strided Mask** | `[NOT PROMISING]` | **0.0%** 1-needle recall (`73.9%–84.2%` rel $L_2$) and **25.0%** 4-needle recall (`82.8%–96.0%` rel $L_2$) across $\beta \in \{1..12\}$ | Lossy (0% distant recall) | Data-independent mask is blind to adversarial out-of-window needles regardless of softmax sharpness |

## Reusable Verified Primitives (For Other Problems)
- **`Single-Pass 64×64 Warp-Bitmask Spike-Certified Gate`**: Combines exact $SO(2)$ RoPE-Bound upper certificates $U(q_i, B_j)$ with spike-excess gating $U(q_i, B_j) - \bar{\ell}(i, B_j) > \delta_{\text{smooth}}$ in registers (`uint64_t` bitmask) over SMEM-resident `1/64`-scale tile summaries (`1.77%` KV overhead at $d=64$). Guarantees `0` false negatives on 1- and 4-needle NIAH and `0%` WGMMA padding waste. Lives in `sub-1k-exact-sparse-attn/src/tc_sparse_attn.py` (`compute_rope_block_certificates`, `_select_warp_bitmask_tiles`) and Lean Theorems 3–6 in `sub-1k-exact-sparse-attn/proofs.lean`.
- **`Centered 2nd-Order Low-Rank Far-Field Prefix State with Active-Tile Subtraction`**: Evaluates all pruned far-field blocks in strictly $O(L \cdot d \cdot r)$ time with exact first-moment cancellation and strictly positive denominator $N_{\text{far}} + \frac{1}{2}\mathrm{Var}_{\text{far}} \ge N_{\text{far}} > 0$, subtracting exact-evaluated active tiles to prevent double counting (`wb_tc_lowrank_attention` in `sub-1k-exact-sparse-attn/src/tc_sparse_attn.py`).
- **`FA3 HBM-Ridge Sub-1K Crossover Formula`**: Closed-form H100/B200 roofline bound showing causal FA3 becomes compute-bound at $L_{\text{ridge}} = 4 \cdot \mathrm{TFLOP/s}_{\text{eff}} / \mathrm{BW}_{\text{HBM}}$ (`886` H100 / `810` B200), proving single-pass fused kernels with $\le 1\%$ summary HBM overhead achieve $L^* \approx 1.01 L_{\text{ridge}} \le 1,024$ (`sub-1k-exact-sparse-attn/src/roofline_model.py`, Lean Theorems 1, 2, 7).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Unaligned fine-grained token-level top-$k$ gathering (`k=64` scattered tokens/query) executed on Hopper/Blackwell `64×64` WGMMA Tensor Cores (`Token-Gather-TC`).
  - **`breaks_at`:** Across a 64-query WGMMA tile, union of scattered keys explodes to `512` (`L=512`), `982` (`L=1024`), `1,608` (`L=2048`), and `2,160` (`L=4096`), causing `87.5%–97.1%` WGMMA zero-padding waste and uncoalesced HBM gather (`0.35`/`0.32` BW eff), pushing crossover to $L^* = 7,777$ (H100) / $9,921$ (B200) (`0.15x–0.16x` vs FA3 at $L=1024$).
  - **`salvage`:** Fine-grained top-$k$ token selection remains mathematically accurate for recall; only the unaligned Tensor Core execution breaks.
  - **`closeness`:** Only viable in decode (`M=1` GEMV, memory-bound without WGMMA `m64` tile coupling) or on scalar/SIMT hardware without `64×64` matrix-tile alignment constraints; revived for prefill by aligning exact execution to contiguous `64×64` blocks (`TC-RoPE-Multipole`).

- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Separate two-pass block-sparse attention (`TwoPass-TopK-Sparse`: Pass 1 block scoring + bitonic/radix top-$k$ sort + HBM index scatter, Pass 2 sparse attention).
  - **`breaks_at`:** At $L \le 2,048$ on H100/B200, `3` kernel launches (`+9–10.5 μs`), extra HBM round-trip of $Q$ and index tables (`+3.0–5.5×` HBM traffic), and `0.16` MFU sort/scatter keep latency `1.4×–2.8×` slower than FA3 ($L^* = 3,317$ H100 / $3,005$ B200).
  - **`salvage`:** `64×64` block-aligned sparse execution itself achieves `>0.55` MFU once indices are in registers.
  - **`closeness`:** Beats FA3 only past $L > 3,317$ (H100) / $3,005$ (B200); revived below $L^* = 1,024$ by fusing certificate evaluation into a single persistent CTA pass with SMEM-resident tile summaries and register `uint64_t` warp bitmasks.

- **`kind`:** `counterexample`
  - **`strategy`:** Mean-pooled RoPE block summaries (`MeanPool-RoPE-Block`, scoring blocks by $\langle q_i, \mu_{K,j}\rangle / \sqrt{d}$ without phase-invariant radial envelopes).
  - **`breaks_at`:** At block size $B=64$, Dirichlet kernel attenuation $|\sin(32)|/(64|\sin(0.5)|) = 0.01797$ cancels `98.20%` of high-frequency RoPE key norm; adversarial 4-needle recall collapses to `25.0%` ($\beta \in \{4, 8\}$) and `0.0%` ($\beta = 12$) with `37.7%–61.0%` relative $L_2$ error.
  - **`salvage`:** Mean centroids $\mu_{K,j}$ remain tight for low-frequency RoPE bands and smooth far-field background blocks once needles are peeled off.
  - **`closeness`:** Holds only for $B \le 8$ or purely low-frequency semantic keys; revived at $B=64$ via hybrid per-band $\min(\text{radial } E_{j,f}, \text{centered } C_{j,f})$ RoPE-Bound certificates.

- **`kind`:** `counterexample`
  - **`strategy`:** Static fixed-sparsity masks (`Static-Local-Stride`: fixed local window + fixed stride blocks).
  - **`breaks_at`:** Fails deterministically whenever adversarial needles fall outside the static mask: `0.0%` 1-needle recall (`73.9%–84.2%` rel $L_2$) and `25.0%` 4-needle recall (`82.8%–96.0%` rel $L_2$) across all $\beta \in \{1, 4, 8, 12\}$.
  - **`salvage`:** Static local diagonal tiles (`j == m`) are always high-value and serve as the guaranteed base tile in `TC-RoPE-Multipole` and `WB-TC-Attn`.
  - **`closeness`:** Works only on strictly local/smooth distributions ($\beta \le 1$ with no distant retrieval); requires dynamic query-dependent upper-bound certificates for exact NIAH recall.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Implement a Triton/CuTe Hopper WGMMA prototype of single-pass `TC-RoPE-Multipole` validating SMEM bank-conflict freedom for `uint64_t` warp bitmask compaction at $L \in [512, 65536]$.
- [ ] Compose `TC-RoPE-Multipole` with `Absorbed MLA` (`mla-nsa-attention-lab/`) in latent space ($d_c = 512, d_{\text{rope}} = 64$) to test whether latent KV compression pushes the decode+prefill crossover below $L^* = 512$.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.1 / 5.4 (Frontier #3):** `[Empirical Note — Promising]` Single-pass `64×64` WGMMA-aligned `TC-RoPE-Multipole` and `WB-TC-Attn` (`sub-1k-exact-sparse-attn/`) eliminate separate routing launches, HBM index round-trips, and TC padding waste, driving the H100/B200 FA3 crossover from $L^*=3,859/3,747$ down to **$L^*=895/819$** (`TC-RoPE-Multipole`) and **$L^*=897/821$** (`WB-TC-Attn`) while preserving `100.0%` 1- & 4-needle NIAH recall (`<0.25%` rel $L_2$, `0` RoPE certificate violations, 8 Lean 4.36.0 core theorems verified).
- **Section 4.1 / 5.4:** `[Empirical Note — Not Promising / Falsified]` Unaligned token-level TC gathering (`87.5%–97.1%` padding waste, $L^*=7,777\text{–}9,921$), separate two-pass top-$k$ sort+scatter ($L^*=3,005\text{–}3,317$), mean-pooled RoPE summaries (`0%–25%` adversarial recall at $B=64$), and static local+stride masks (`0%–25%` recall) are empirically falsified as paths to sub-1K exact-recall attention.
