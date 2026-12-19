# Graveyard of Failed & Rejected Low-Rank Optimization Designs (`GaLore`)

Each rejected design below was quantitatively evaluated in `sim.py` on the full-rank `256 x 256` optimization task and formally bounded in `proofs.lean`.

## 1. Fixed-Subspace LoRA (`fixed_lora_r16`, `fixed_lora_r32`)
- **Failure Mode:** Permanent rank-`r` expressivity ceiling (`rank(W - W0) <= r`) prevents convergence on full-rank pretraining or high-rank adaptation targets.
- **Exact Quantitative Breakpoint (`breaks_at`):** Breaks whenever target rank `rank(W_star) > r` (Theorem `lora_permanent_rank_deficit`, `0 < min(m, n) - r`).
- **Measured Failure Metrics (`256 x 256`, `400` steps):**
  - `fixed_lora_r16`: trapped at **`eff_rank = 16/256`**, final loss **`2.59273`** (`rel_err = 0.7270`) — **`6.55x` worse loss** than `galore_r16` (`0.39557`, `eff_rank = 256/256`) while using **more** optimizer memory (`64.0 KB` vs `48.0 KB`).
  - `fixed_lora_r32`: trapped at **`eff_rank = 32/256`**, final loss **`1.98823`** (`rel_err = 0.6451`) — **`8.17x` worse loss** than `galore_r32` (`0.24339`, `eff_rank = 256/256`).

## 2. Per-Step Full SVD Refresh (`refresh_period T = 1`)
- **Failure Mode:** Recomputing SVD of `G in R^{m x n}` (`O(min(m, n)^2 * max(m, n))`) on every single optimization step turns optimizer step time into an SVD bottleneck.
- **Exact Quantitative Breakpoint (`breaks_at`):** Breaks for `T = 1` (executes `400` SVDs over `400` steps vs `20` SVDs at `T = 20`, a **`20.0x`** redundant SVD overhead).
- **Formal Root Cause:** Theorem `periodic_svd_amortization_reduction` (`S < T * S`, eliminating `(T - 1) * S` SVDs).

## 3. Unscaled / Mismatched Subspace Transition Shock (Rotating `M_r` While Resetting `V_r` & Bias Correction)
- **Failure Mode:** Carrying over a non-zero rotated first moment `M_new = (P_new^T P_old) M_old` while resetting `V_r = 0` and `sub_step = 0` divides stale momentum by `(1 - beta1^1) = 0.1` against a fresh `V_hat = R_new^2`, producing `10x–1000x` update spikes on every subspace switch.
- **Exact Quantitative Breakpoint (`breaks_at`):** Breaks immediately on the first subspace refresh (`t = T`), causing catastrophic divergence (`final_loss > 1.7e8` at `r = 16` and `> 3e32` at `r = 32` in our `sim.py` experiment!).
- **Why Clean Subspace Reset Wins:** Resetting both `m_r` and `v_r` cleanly at `t % T == 0` eliminates transition shocks completely and yields smooth convergence to full rank `256/256`.

## 4. Wrong-Side Projection on Rectangular Matrices (`m < n` Using Left Projection `P`)
- **Failure Mode:** Using left projection `P in R^{m x r}` (`M, V in R^{r x n}`) when `m < n` forces Adam states to scale with the **larger** dimension `n` instead of `m`, wasting up to `~2x` optimizer memory.
- **Exact Quantitative Breakpoint (`breaks_at`):** Breaks whenever `m < n` (e.g., `128 x 512, r = 16`: left projection uses `72 KB` vs right projection `48 KB`, **`1.50x`** wasted memory).
- **Formal Root Cause:** Theorem `galore_left_vs_right_projection_memory_optimal` (`m <= n -> 2mr + nr <= 2rn + mr`).
