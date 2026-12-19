# Graveyard: Rejected & Failed Deep Residual Transformer Designs

Every rejected design below was evaluated in `sim.py` on the exact same 12-layer (`d = 24`) nonlinear sequence benchmark (`140` steps, `lr = 0.14`, `seed = 42`, target loss `1.50`).

---

## 1. `[NOT PROMISING]` Vanilla 12-Layer Residual Stack (`vanilla_deep`)
- **Design**: Standard sequential residual stack with random-initialized output projections (`W_out ~ 0.65 / sqrt(d)`), no U-Net skips, no Value-Embedding reuse.
- **Failure Mode (`breaks_at`)**: Suffers `2.61x` early variance amplification, `InitKappa = 32.42`, full sequential encoder gradient depth (`MaxDepth = 11`), and severe mid-training Jacobian ill-conditioning (`FinalKappa = 59,131,636.18`), stalling convergence.
- **Verified Quantitative Evidence**:
  - `FinalLoss = 0.2950`, `Steps = 33` (`1.00x` baseline) vs `modded_unet_ve_zero` **`0.1399`** (`-52.6%` loss) in **`19` steps** (`1.67x` FLOP speedup).

---

## 2. `[NOT PROMISING]` U-Net Skips Without Zero-Init Output Projections (`unet_no_zero_init`)
- **Design**: Symmetric U-Net encoder-decoder skip connections (`alpha_i = 1.0`), but keeping standard random-init output projections `W_out != 0`.
- **Failure Mode (`breaks_at`)**: Adding unattenuated encoder activations into already-amplified random-init decoder streams compounds forward variance exponentially (`71.58x` init variance blowup!), causing early gradient clipping saturation and **slower** convergence than vanilla!
- **Verified Quantitative Evidence**:
  - `InitVarRatio = 71.58x`, `Steps = 37` (**`0.89x`**, `11%` slower per FLOP than `vanilla_deep`), `FinalLoss = 0.2237`.

---

## 3. `[NOT PROMISING]` Overscaled U-Net Skip Gain (`unet_overscaled_alpha`, `alpha = 2.5`)
- **Design**: Aggressive U-Net skip gain (`alpha_i = 2.5`) without zero-initialized output projections.
- **Failure Mode (`breaks_at`)**: Forward activation variance explodes to **`368.53x`** at step 0, saturating RMSNorm backward Jacobians and severely delaying optimization.
- **Verified Quantitative Evidence**:
  - `InitVarRatio = 368.53x`, `Steps = 48` (**`0.68x`** — `32%` slower per FLOP than `vanilla_deep`), `FinalLoss = 0.2666`.

---

## 4. `[INCOMPLETE ABLATION]` Zero-Init Output Projections Only (`zero_init_only`)
- **Design**: Zero-initialized residual output projections (`W_out = 0`), omitting U-Net skips and Value-Embedding residual reuse.
- **Failure Mode (`breaks_at`)**: Achieves exact `InitVarRatio = 1.00x` and `InitKappa = 1.00` at step 0, but once training moves `W_out` away from zero, the full depth-11 sequential chain degrades spectral conditioning (`FinalKappa = 2,123.28`, `9.84x` worse than `modded_unet_ve_zero`) and leaves `-29.7%` final loss on the table.
- **Verified Quantitative Evidence**:
  - `FinalKappa = 2,123.28` (vs `215.75`), `FinalLoss = 0.1991` (vs `0.1399`), `Steps = 23` (`1.43x` vs `1.67x`).
