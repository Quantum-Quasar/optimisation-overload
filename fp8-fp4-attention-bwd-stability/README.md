# `fp8-fp4-attention-bwd-stability` — Dynamic LSE-Guard & Exact Gradient Stability for FP8/FP4 FlashAttention Backward

**Wave 17 Research Lab** investigating exact gradient stability, log-sum-exp (LSE) anchoring, asymmetric micro-scaling, and stochastic rounding for FP8 (`E4M3FN`/`E5M2`) and FP4 (`E2M1`) FlashAttention backward passes (`dQ, dK, dV`) under long-context (`L=1K..64K`) and $\pm 12\sigma$ attention-sink / channel-outlier spikes.

## Problem Statement & Failure Mechanisms

In FlashAttention backward, each tile $(i, j)$ recomputes $S_{ij} = \beta Q_i K_j^T$ and $P_{ij} = \exp(S_{ij} - \text{LSE}_i)$, then evaluates:
$$dV_j \mathrel{+}= P_{ij}^T dO_i, \qquad dP_{ij} = dO_i V_j^T, \qquad dS_{ij} = P_{ij} \odot (dP_{ij} - D_i), \qquad dQ_i \mathrel{+}= \beta \, dS_{ij} K_j, \qquad dK_j \mathrel{+}= \beta \, dS_{ij}^T Q_i,$$
where $D_i = \text{rowsum}(dO_i \odot O_i)$. Under long context ($L=1\text{K}\dots 64\text{K}$) and $\pm 12\sigma$ attention sinks, four distinct numerical cliffs break standard low-precision backward kernels:

1. **E4M3 `P`/`dP`/`dS` Underflow Cliff**: Unscaled FP8-E4M3FN has minimum subnormal $2^{-9} = 1/512$, so uniform attention weights $1/L$ flush to exact `0` for all $L > 512$ (`97.3%–100.0%` underflow at `L=4K..64K`). Even per-tensor scaled Split-FP8 (`p_scale = 1/448`) underflows whenever $\text{LSE}_i - S_{ij} > \ln(448 \times 512) = 12.343$, flushing `41%–50%` of non-sink probabilities under $\pm 12\sigma$ sinks.
2. **Sink-Token Catastrophic Cancellation in $(dP_{i,0} - D_i)$**: When a sink token absorbs $P_{i,0} \approx 1$, $O_i \approx V_0 \implies dP_{i,0} \approx D_i$. Truncating `dP` to 2-bit-mantissa `E5M2` before subtracting a BF16-computed `D_i` leaves `100%` quantization noise in `dP_0 - D_i`, which is then amplified by $\|K_0\|$ inside `dQ` (`0.27–0.43` rel-L2 error in Split-FP8).
3. **Un-Anchored LSE Overflow at High Logit Temperature**: Evaluating $\exp(S_{ij})$ without subtracting $m_i$ or $\text{LSE}_i$ overflows FP8-E4M3 past $\ln(448) = 6.105$ and FP16 past $\ln(65504) = 11.090$, injecting tens of thousands of `NaN`s into `dQ, dK, dV`.
4. **Long-Context `dK/dV` Accumulator Swamping & Unrotated FP4 `dQ` Divergence**: Deterministic BF16 RTNE swamps small per-block updates below $0.5 \cdot \text{ulp}_{\text{BF16}}(1.0) = 2^{-8} = 0.00390625$ across $N_b = L / B_r = 1024$ blocks (`0.5901` rel-L2 error at `L=64K`), while unrotated FP4-E2M1 diverges on `dQ` (`0.56–0.67` rel-L2) past $\pm 9\sigma$ outliers.

## Novel Method: `LSE-Guard-AttnBwd`

`LSE-Guard-AttnBwd` resolves all four cliffs at `8.50` effective bits/element (`>1.88x` bandwidth compression vs BF16, `>3.76x` vs FP32):

1. **Block-Wise Online LSE-Anchored Softmax Rescaling**: Inside each tile $(i, j)$, compute local tile max $m_{ij} = \max_c S_{ic}$ and factor $P_{ij} = \alpha_{ij} \tilde{P}_{ij}$ with
   $$\tilde{P}_{ij} = \exp(S_{ij} - m_{ij}) \in (0, 1], \qquad \alpha_{ij} = \exp(m_{ij} - \text{LSE}_i) \in (0, 1].$$
   Because $\max_c \tilde{P}_{ic} = 1.0$ in every tile (even non-sink tiles at $L=64\text{K}$ where $\alpha_{ij} \sim 10^{-8}$), $\tilde{P}_{ij}$ uses full `E4M3` precision with `B=16` `E5M2` micro-scales (`0.01%–0.65%` underflow) and folds the FP32 scalar $\alpha_{ij}$ into the tile epilogue.
2. **Fused FP32 Register Subtraction $(dP_{ij} - D_q)$**: Accumulates $dP_{ij} = dO_i V_j^T$ in FP32 MMA registers and subtracts self-consistent $D_q = \text{rowsum}(dO_q \odot O_q)$ *before* quantizing $d\tilde{S}_{ij} = \tilde{P}_{ij} \odot (dP_{ij} - D_q)$ into `B=16` `E5M2` micro-scaled `E5M2`, eliminating sink-token catastrophic cancellation.
3. **Unbiased Stochastic Rounding on BF16 `dK/dV` Tile Accumulators**: Preserves sub-half-ULP non-sink gradient contributions across $N_b = 1024$ query blocks (`12.7x` lower error than BF16-RTNE at `L=64K`).

## Headline Quantitative Results

### 1. Long-Context Scaling Sweep (`L=1K..64K`, $\pm 12\sigma$ Attention Sink & Channel Outliers)
| Context `L` | Naive Unscaled E4M3 (`mean_l2` / `P_uf`) | Split-Format FP8 (`mean_l2` / `P_uf`) | **`LSE-Guard-AttnBwd` (`mean_l2` / `P_uf` / `dS_uf`)** | Gain vs Split FP8 |
| :--- | :--- | :--- | :--- | :--- |
| **1,024** | `0.2261` (`94.6%`) | `0.2672` (`45.8%`) | **`0.0430`** (`0.65%` / `0.00%`) | **6.2x** |
| **4,096** | `0.2303` (`99.2%`) | `0.2766` (`49.5%`) | **`0.0675`** (`0.35%` / `0.22%`) | **4.1x** |
| **16,384** | `0.3105` (`100.0%`) | `0.2887` (`41.4%`) | **`0.0714`** (`0.04%` / `0.00%`) | **4.0x** |
| **65,536** | `0.2465` (`100.0%`) | `0.4340` (`46.0%`) | **`0.0483`** (`0.01%` / `0.00%`) | **9.0x** |

### 2. Falsification Graveyard Summary (`breaks_at` Cliffs)
- **E4M3 `P`/`dP`/`dS` Underflow Cliff**: Breaks above $L > 512$ (`41.0% -> 97.3%` P UF at `L=512..4096`, `mean_l2=0.7641` at `0sigma`; `100.0%` P UF at `L=64K, 12sigma`).
- **FP4 Unrotated `dQ` Divergence**: Breaks at $\sigma \ge 9.0$ (`dQ_l2`: `0.5557` at $9\sigma$, `0.6743` at $12\sigma$, `0.5713` at $16\sigma$ vs `0.1565–0.1744` for WHT-rotated FP4 + LSE-Guard and `0.0433–0.0699` for FP8 LSE-Guard).
- **Un-Anchored LSE Overflow**: Breaks past $\max(S) > \ln(448) = 6.105$ in E4M3 (`33,024` NaNs at `max_S=7.62`) and $\max(S) > \ln(65504) = 11.090$ in FP16 (`16,512–19,712` NaNs at `max_S=11.43..30.47`), vs `0` overflows in `LSE-Guard-AttnBwd`.
- **BF16 RTNE `dK/dV` Accumulator Swamping**: Breaks below $0.5 \cdot \text{ulp}_{\text{BF16}}(1.0) = 2^{-8}$ (`0.5901` rel-L2 at `L=64K` vs `0.0463` with unbiased SR, a **12.7x** gain).

## Machine-Checked Lean 4 Proofs (`proofs.lean`)

8 pure Lean 4.37.1 `Init` theorems (ZERO `import Mathlib`, ZERO `sorry`, ZERO custom axioms) formalize:
1. `lse_shift_invariance_discrete`
2. `anchored_logit_nonpositive_no_overflow`
3. `e5m2_vs_e4m3_dp_dynamic_range`
4. `e4m3_vs_e5m2_long_context_underflow_cliff`
5. `block_accumulator_precision_monotonicity`
6. `stochastic_rounding_exact_unbiasedness`
7. `softmax_ds_magnitude_bound`
8. `attention_bwd_bandwidth_compression`

## Reproduction Commands

```bash
$HOME/.elan/bin/lean fp8-fp4-attention-bwd-stability/proofs.lean
python3 fp8-fp4-attention-bwd-stability/verify.py
python3 -m pytest fp8-fp4-attention-bwd-stability/ -v
```
