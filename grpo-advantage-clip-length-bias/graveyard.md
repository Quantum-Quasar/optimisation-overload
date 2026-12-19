# Falsification Graveyard: Rejected GRPO Advantage & Normalization Designs

Every rejected design below was empirically tested in `sim.py` and verified in `verify.py` / `test_debias_grpo.py`. Do not revive these approaches without fixing their exact `breaks_at` failure mode.

---

## 1. Standard GRPO (`1/L_i` Sequence-Mean Loss + `1/std(r)` Division + Symmetric `[0.80, 1.20]` Clipping)
- **`kind`:** `regime_inversion`
- **`strategy`:** Normalize each sequence's token loss by its own length `1/L_i`, divide group advantages by `std(r) + 1e-8`, average over all `M` groups including zero-variance groups, and apply symmetric clipping `[0.80, 1.20]`.
- **`breaks_at`:**
  1. **Wrong-response length inflation:** Under `1/L_i`, a `320`-token wrong response receives a **`10.0x` weaker** per-token penalty than a `32`-token wrong response, driving `mean_wrong_len` to **`278.86` tokens** (`87.5%` long-wrong share on Hard prompts vs `72.89` tokens / `15.2%` for `DebiasGRPO-Norm`, a **3.83x** inflation!).
  2. **Difficulty bias amplification:** At $G=16$, `1/std(r)` upweights extreme $p=1/16$ prompts by **`2.0656x`** relative to balanced $p=0.5$ prompts.
  3. **Accuracy & entropy collapse:** Converges to **`81.44%` Pass@1** (`-7.68 pts` below `DebiasGRPO-Norm`'s `89.12%`) and collapses policy entropy to **`0.053`** (vs `0.082`).
- **`salvage`:** Group-centered baseline `r_i - mean(r)` remains exact and critic-free (Theorem 1).
- **`closeness`:** Requires replacing `1/L_i` with constant-scale token-level normalization, removing `1/std(r)`, filtering zero-variance groups, and using asymmetric Clip-Higher `[0.80, 1.28]`.

## 2. Naive Sequence-Mean GRPO (`1/L_i` Without `1/std(r)` Division)
- **`kind`:** `false_step`
- **`strategy`:** Remove `1/std(r)` (Dr.GRPO advantage `r_i - mean(r)`) while retaining per-sequence `1/L_i` loss averaging.
- **`breaks_at`:** Removing `1/std(r)` alone **fails to prevent length collapse**: `mean_wrong_len` still explodes to **`276.46` tokens** (`87.8%` long-wrong share on Hard prompts), and `Pass@1` stalls at **`80.81%`** (`-8.31 pts` below `DebiasGRPO-Norm`).
- **`salvage`:** Confirms empirically that `1/L_i` sequence normalization — not `1/std(r)` — is the primary causal driver of wrong-response length inflation.
- **`closeness`:** Must pair `r_i - mean(r)` with constant-scale (`1/L_max`) or global token-level loss normalization.

## 3. Unclipped Off-Policy REINFORCE (`mu = 4` Inner Epochs, No Trust-Region Clipping)
- **`kind`:** `counterexample`
- **`strategy`:** Use constant-scale unbiased advantages and token-level normalization without PPO/GRPO importance-ratio clipping across $\mu = 4$ off-policy inner epochs.
- **`breaks_at`:** On inner epochs 2–4, importance ratios blow up (`max_rho_seen = 1.65` vs `1.41` for `DebiasGRPO-Norm`), causing off-policy gradient overshooting that degrades final `Pass@1` to **`83.01%`** (`-6.11 pts` below `DebiasGRPO-Norm`'s `89.12%`).
- **`salvage`:** Token-level normalization still keeps `mean_wrong_len` low (`71.57` tokens).
- **`closeness`:** Unclipped REINFORCE is safe only for strictly on-policy single-epoch updates ($\mu = 1$, $\rho \equiv 1$); multi-epoch RLVR requires asymmetric Clip-Higher `[0.80, 1.28]`.

## 4. Naive All-Group Batch Averaging Under Zero-Variance Reward Groups
- **`kind`:** `overhead_exceeds_gain`
- **`strategy`:** Include all-correct (`r_i = 1`) and all-wrong (`r_i = 0`) groups in the `1/M` batch denominator instead of dynamically filtering zero-variance groups.
- **`breaks_at`:** Every zero-variance group contributes identically `0` gradient (Lean 4 Theorem 2), shrinking the effective step size by `(M - K_zv) / M` (Theorem 8) as pass rate rises on Easy prompts or stalls on Hard prompts — wasting rollout compute and slowing convergence.
- **`salvage`:** Zero-variance groups are detectable in $O(G)$ scalar ops before backpropagation.
- **`closeness`:** Dynamic active-group normalization (`1 / M_active`) or DAPO dynamic resampling restores `100%` effective step weight.
