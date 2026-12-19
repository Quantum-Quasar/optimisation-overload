# Falsification Graveyard — `CORDIC Shift-and-Add RoPE & FFT`

Documented naive CORDIC and hardware trigonometric designs tested and rejected due to angular divergence, gain blowup, or excessive SRAM LUT area.

---

## 1. `[NOT PROMISING]` CORDIC Without Quadrant Reduction Outside $[-\pi/2, \pi/2]$
- **Design:** Feed raw RoPE angles $\theta_{m, i} = m \cdot 10000^{-2i/d}$ (which reach $\theta = 1023\text{ rad} \gg \pi/2$ at `seq = 1024`) directly into CORDIC without reducing into $[-\pi/2, \pi/2]$.
- **Theoretical Failure:** The maximum representable CORDIC convergence angle is $\sum_{i=0}^{\infty} \arctan(2^{-i}) \approx 1.743286\text{ rad} \approx 99.88^\circ$. Any angle $|\theta| > 1.7433$ saturates all signs $d_i = \text{sign}(\theta)$ and leaves a catastrophic residual angle $|\theta| - 1.7433\text{ rad}$.
- **Observed Failure:** Produces `O(1)` rotation error (`>100%` error) on almost every RoPE position `m >= 2` for high-frequency dimensions `i = 0..8`.
- **Fix:** Exact quadrant reduction `k = round(theta / pi)`, `theta_red = theta - k * pi ∈ [-pi/2, pi/2]`, with exact sign flip `(-1)^k` (proved to cover `[-\pi/2, \pi/2]` in `cordic_convergence_angle_coverage`).

## 2. `[NOT PROMISING]` Uncompensated CORDIC Gain Blowup ($1 / K_n \approx 1.64676$)
- **Design:** Run CORDIC micro-rotations directly on `(q_{2i}, q_{2i+1})` without pre-scaling by $K_n = \prod_{i=0}^{n-1} (1 + 2^{-2i})^{-1/2} \approx 0.607252935$ (or folding $K_n$ into the preceding `W_q / W_k` projection weights).
- **Theoretical Failure:** By `cordic_norm_scaling_general`, each stage scales norm squared by $(1 + 2^{-2i})$. Across $n \ge 16$ stages, every rotated vector norm inflates by **`1.646760×`** (`+64.7%` norm error), and RoPE attention logits $q^\top k$ inflate by **$1 / K_n^2 \approx 2.7118\times$**, distorting softmax temperature and causing attention entropy collapse.
- **Verified in:** `test_uncompensated_gain_equals_inverse_K_n` (uncompensated ratio = `1.646760258121`, vs compensated norm error `< 1e-14`).

## 3. `[NOT PROMISING]` Naive Direct `sin/cos` LUT + 4-Multiplier RoPE on Edge NPUs
- **Design:** Precompute a dense $2^B$-entry `sin/cos` SRAM lookup table (e.g. `4,096`–`65,536` entries for 12–16 bit phase resolution) plus `4` hardware FP/INT multipliers per 2D RoPE pair (`262,144` multipliers for `seq = 1024, head_dim = 128`).
- **Theoretical & Hardware Failure:** Consumes **`>170×` more LUT SRAM** (`4,096` entries vs `24` entries for 24-iter CORDIC, proved in `cordic_lut_sram_compression`) and requires full multiplier arrays instead of shift-and-add pipelines (`0` loop multipliers, proved in `cordic_zero_multipliers`).
- **Breaks at:** Area- and power-constrained Edge NPUs / ASICs where SRAM and DSP multipliers dominate silicon area.
