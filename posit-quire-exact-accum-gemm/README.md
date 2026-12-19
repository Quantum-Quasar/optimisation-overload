# Posit-8/16 + Quire Exact Fused Dot-Product Accumulation

Wave 51 research lab investigating Posit(16, 2) + 256-bit Quire and block-scale-centered Posit(8, 1) + 128-bit Quire fused dot-product accumulation for eliminating catastrophic cancellation in deep Transformer attention logits and single-pass LayerNorm variance.

## Pathways Tested
1. **Novel Algorithm 1 — `Posit16-Quire256-FusedDot` (`[PROMISING]`):** Exact Posit(16, 2) operands accumulated into a 256-bit fixed-point Quire superaccumulator with a single final rounding.
2. **Novel Algorithm 2 — `Posit8-Quire128-TaperedAttn` (`[PROMISING]`):** RMS power-of-2 block-scale centering keeping attention vectors inside the Posit(8, 1) golden tapered zone $[0.25, 4.0]$ (4 fraction bits vs FP8 E4M3's 3) paired with a 128-bit Quire.
3. **Dead End D1 — `Naive-Posit16-NoQuire-SeqAccum` (`[NOT PROMISING]`):** Sequential Posit(16, 2) FMA rounding after every term without a Quire.
4. **Dead End D2 — `Unscaled-Posit8-OutlierTail-GEMM` (`[NOT PROMISING]`):** Unscaled Posit(8, 1) applied directly to $\pm 12\sigma$ outlier activations where regime bits consume all fraction bits.

## Headline Quantitative Results (Deterministic `seed=2026`)
| Benchmark | `Posit16-Quire256` | `Posit8-Quire128 (Centered)` | `NoQuire Posit16 (D1)` | `Unscaled Posit8 (D2)` | `FP16 / FP8 Baseline` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Catastrophic Cancellation ($K=128$) | **`0` exact accum err (`3.9e-5` 1-round rel)** | — | `1.0016` rel err | — | `1.0017` (FP16) |
| Shifted LayerNorm Var ($\mu=1024$) | **`+1.4219` (positive, safe)** | — | `-524288.0` (NaN crash) | — | `-261376.3` (FP16 NaN) |
| Gaussian Attention Dot ($K=64$) | — | **`0.02668` RMSE** | — | — | `0.04039` (FP8 E4M3) |
| Outlier Attention Dot ($\pm 12\sigma$) | — | **`0.00594` RMSE** | — | `0.91832` (**154.7x worse**) | `0.004`–`0.04` (FP8) |

## Reproduction
```bash
/usr/bin/lean posit-quire-exact-accum-gemm/proofs.lean
python3 posit-quire-exact-accum-gemm/verify.py
pytest -q posit-quire-exact-accum-gemm/
```
