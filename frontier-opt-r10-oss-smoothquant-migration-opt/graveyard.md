# Graveyard — Rejected Naive Designs for W8A8 Quantization Under Activation Outliers

All quantitative failure modes below are deterministically reproduced in `sim.py` and verified by `verify.py`.

---

## 1. `[NOT PROMISING]` Naive Per-Tensor W8A8 INT8 Quantization (`Naive W8A8`)
- **Idea:** Quantize raw LLM activations $X$ and weights $W$ directly with symmetric per-tensor INT8 scaling without migrating per-channel outliers.
- **Why it breaks (`breaks_at`: persistent channel outliers $\ge 20\times\text{–}100\times$ normal channel magnitude):** A handful of outlier channels (`max|X| = 368.74` across 8/512 channels) stretches the single per-tensor INT8 step size $\Delta_X = 368.74 / 127 \approx 2.90$, collapsing the remaining 504 normal channels (magnitude $\approx 1\text{–}3$) into just `0` or `±1` quantization bins.
- **Verified metrics (`tokens=512, d_in=512, d_out=512`):** Output MSE explodes to **`0.62141`** (`rel_L2 = 6.46%`) vs SmoothQuant ($\alpha=0.5$) at **`0.03167`** (`rel_L2 = 1.46%`, **`19.6×` lower MSE**).

## 2. `[NOT PROMISING]` Per-Channel Activation Quantization (`scale_x[j]` inside GEMM)
- **Idea:** Assign an independent INT8 scale $s_X[j]$ to each input channel $j$ of $X$ during the INT8 GEMM inner reduction loop.
- **Why it breaks (`breaks_at`: hardware INT8 Tensor Core IMMA inner-dimension reduction):** In $Y_{i,k} = \sum_j (s_X[j] X^q_{i,j})(s_W W^q_{j,k})$, a scale depending on the reduction index $j$ **cannot be factored outside $\sum_j$**, forcing dequantization inside the inner loop and destroying INT8 Tensor Core throughput. SmoothQuant achieves per-channel scaling *before* quantization by migrating $s_j$ offline into LayerNorm and $W$, leaving a pure per-tensor INT8 GEMM with **0 extra runtime FLOPs**.

## 3. `[NOT PROMISING]` Unclamped Migration Scales on Dead Channels (`act_scale = 0` or `weight_scale = 0`)
- **Idea:** Compute `s = (act_scales ** alpha) / (weight_scales ** (1 - alpha))` and `gamma' = gamma / s` without clamping (`min=1e-5`).
- **Why it breaks (`breaks_at`: any pruned/ReLU-dead channel with `max|X_j| = 0` or `max|W_j| = 0`):** Zero `act_scales[j]` sets `s_j = 0`, causing `gamma[j] / 0 = ±inf` / `NaN` during LayerNorm fusion; zero `weight_scales[j]` divides by zero immediately. Clamping both `weight_scales` and `scales` to `min_scale = 1e-5` (matching `mit-han-lab/smoothquant/smoothquant/smooth.py::smooth_ln_fcs`) guarantees finite fused parameters.

## 4. `[NOT PROMISING]` Extreme Migration ($\alpha = 0.0$ or $\alpha = 1.0$)
- **Idea:** Push 100% of quantization difficulty onto weights ($\alpha=1.0$) or leave 100% on activations ($\alpha=0.0$).
- **Why it breaks (`breaks_at`: $\alpha \in \{0.0, 1.0\}$):** Both extremes leave a massive dynamic-range imbalance (`max|W'| = 53.55` at $\alpha=1.0$, `max|X'| = 53.55` at $\alpha=0.0$), yielding `MSE = 0.625–0.628` (`1.0×` vs naive — zero gain!), whereas balanced $\alpha=0.5$ hits the exact minimax geometric mean (`max|X'| = max|W'| = 7.32`) and achieves **`19.6×` MSE reduction**.
