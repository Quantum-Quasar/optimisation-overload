# Graveyard: Rejected Naive KV Quantization Designs (`kv-cache-per-channel-asymmetric-int2`)

## G1: Per-Token Key INT2 (`PerToken-Key-INT2`)
- **Kind:** `regime_inversion` / `counterexample`
- **Strategy:** Quantize Key tensors per-token (across head channels, `axis=1`) at INT2 with group size `g = 64`.
- **Breaks At:** Persistent Key channel outliers (`~6.25%` of channels with nonzero bias $\mu \in [\pm 7, \pm 12]$ vs normal channels $\sigma = 0.55$). Sharing a single dynamic range across outlier and normal channels inflates normal-channel step size by `>10x`:
  - Attention logit MAE inflates **8.44x** (`0.9617` vs `AsymKIVI-INT2` `0.1140`).
  - Attention weight TVD inflates **4.62x** (`0.2639` vs `0.0572`).
  - Output cosine similarity collapses to **`0.5978`** (vs `0.9015` for `AsymKIVI-INT2`).
- **Salvage:** Per-token asymmetric INT2 remains accurate for **Value** tensors (`V`), which lack persistent channel outliers.

## G2: Symmetric INT2 (`Sym-INT2-KV`)
- **Kind:** `counterexample`
- **Strategy:** Quantize Key tensors per-channel using symmetric absmax INT2 (`[-a, +a]` over 4 levels, storing only 16-bit scale).
- **Breaks At:** Biased/nonzero-mean Key channels (`0 < lo < hi` or `lo < hi < 0`), where symmetric quantization wastes `>50%` of the 4-level INT2 grid on the empty opposite-sign half-space (Lean 4 Theorem 2: `2*(hi - lo) < 2*hi`):
  - Attention logit MAE inflates **6.48x** (`0.7385` vs `AsymKIVI-INT2` `0.1140`).
  - Attention weight TVD inflates **2.03x** (`0.1159` vs `0.0572`), while saving only `0.25` bits/elem (`2.26` vs `2.51` bits/elem at 128K).
- **Salvage:** Per-channel grouping axis is correct; adding a 16-bit zero-point restores full shift invariance (Lean 4 Theorem 6).

## G3: Zero Residual Streaming Buffer (`R = 0`)
- **Kind:** `false_step`
- **Strategy:** Quantize every newly generated Key/Value token immediately without an FP16 streaming residual buffer (`R = 0`).
- **Breaks At:** Immediate quantization of the newest local-attention window degrades logit MAE (`0.1140 -> 0.1176`), output relative L2 (`0.4958 -> 0.5010`), and attention TVD (`0.0572 -> 0.0588`), while breaking streaming per-channel group alignment (forcing either re-quantization of the active `g=64` group on every decode step or falling back to per-token Key quantization).
- **Salvage:** Holding `R = 128` recent tokens in FP16 adds only `0.013` bits/elem at 128K (`6.37x` compression) while preserving bit-exact local attention and amortizing per-channel quantization flushes to once every `R` tokens.

## G4: Tiny Group Size (`g = 4`)
- **Kind:** `overhead_exceeds_gain`
- **Strategy:** Shrink asymmetric INT2 group size from `g = 64` to `g = 4` to minimize per-group rounding error.
- **Breaks At:** Storing FP16 `(scale, zero_point)` (`32` bits per group) adds `32 / 4 = 8.0` bits/elem of metadata overhead, inflating total effective bit-width from `2.51` to **`10.01` bits/elem** at 128K (**3.98x memory bloat**, Lean 4 Theorem 9). Compression collapses from `6.37x` to **`1.60x`** — strictly worse than `Sym-INT4` (`3.75x` at `g = 64`).
- **Salvage:** `g = 64` hits the optimal Pareto knee (`0.50` bits/elem metadata, `6.37x` compression at 128K).
