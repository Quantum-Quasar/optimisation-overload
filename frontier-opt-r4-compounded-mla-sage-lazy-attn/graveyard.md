# Graveyard: Rejected & Failed Compounded Attention Designs

Every rejected design below was implemented and evaluated in `sim.py` (`L = 1024..16384`, persistent DC-offset latent KV cache, `seed = 42`).

---

## 1. `[NOT PROMISING]` Unsmoothed INT8 on Raw MLA Latent Cache (`MLA-INT8-Unsmoothed`)
- **Design**: MLA absorption + per-token INT8 quantization directly on raw `C_KV` without SageAttention channel mean subtraction (`C_KV - mu`).
- **Failure Mode (`breaks_at`)**: Persistent per-channel DC offsets (`mu ~ N(0, 6.0)`) dominate the per-token amax, wasting >90% of the 127 symmetric INT8 levels on a constant DC bias that softmax ignores anyway!
- **Verified Quantitative Evidence**:
  - `SNR = 76.16 dB` (`rel-L2 = 0.0002`) vs `MLA-Sage-LazyAttn` **`98.42 dB`** (`rel-L2 = 0.0000`, **`-22.26 dB`** accuracy loss).

---

## 2. `[NOT PROMISING]` Sage Smoothing on Shared `C_KV` Without `+ mu` Value Reconstruction (`MLA-Sage-NoMeanRecon`)
- **Design**: Subtracting `mu` from the shared MLA latent cache `C_KV` (`C_tilde = C_KV - mu`) and returning `O_latent = P @ C_tilde` directly without adding back `mu`.
- **Failure Mode (`breaks_at`)**: Softmax shift-invariance holds for **keys** (`Q' (C_KV - mu)^T`), NOT for **values** (`P (C_KV - mu) = P C_KV - mu` since `P 1 = 1`, proved in Theorem 4). Omitting the `+ mu` reconstruction strips the entire DC component of the output!
- **Verified Quantitative Evidence**:
  - **`SNR = 0.00 dB`**, **`rel-L2 = 1.0000`** (total output destruction vs **`98.42 dB`** with `+ mu`).

---

## 3. `[NOT PROMISING]` Eager Online-Softmax Rescaling (`MLA-Sage-INT8-Eager`)
- **Design**: MLA absorption + Sage INT8 smoothing, but executing `O *= exp(m_old - m_new)` on every KV tile (`0%` rescale skip).
- **Failure Mode (`breaks_at`)**: Once MLA + INT8 compresses KV HBM traffic by `32x`, SFU `exp()` + FP32 output-accumulator vector rescaling becomes the dominant decode bottleneck (`47.86 us` vs `7.54 us` at `L = 16K`), forfeiting **`6.35x`** of end-to-end speedup for zero accuracy benefit (`diff = 8.88e-16`).

---

## 4. `[NOT PROMISING]` Unabsorbed FP16 Multi-Head Attention (`MHA-FP16-Ref`)
- **Design**: Standard materialized `K, V` in FP16 with eager online softmax (`1x` KV compression).
- **Failure Mode (`breaks_at`)**: Reads `32x` more KV cache bytes from HBM (`8,192 * 2B` vs `512 * 1B` per token), hitting the HBM bandwidth wall on long-context decode.
- **Verified Quantitative Evidence (`L = 16,384`)**:
  - **`91.38 us`** vs `MLA-Sage-LazyAttn` **`7.54 us`** (**`12.12x`** slower).
