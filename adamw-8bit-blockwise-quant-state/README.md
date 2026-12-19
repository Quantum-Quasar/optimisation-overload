# `adamw-8bit-blockwise-quant-state` (`BlockOpt-8BitAdam`)

**Wave 30 Research Lab** — Blockwise dynamic-exponent 8-bit and 4-bit AdamW optimizer-state (`m_t, v_t`) quantization (`B = 256..2048`), guaranteeing exact HBM reduction (`~4×` / `~8×`), outlier isolation, and strict second-moment non-negativity/non-underflow vs. FP32 AdamW and naive linear INT8/4-bit.

## Technical Overview
1. **Blockwise Scaling (`B ∈ {256..2048}`):** Partitions `m_t` and `v_t` into independent blocks of `B` parameters with per-block FP32 absmax scales (`2B + 8` bytes/block for 8-bit $\implies$ **`3.938×–3.992×`** HBM cut; `B + 8` bytes/block for 4-bit $\implies$ **`7.758×–7.969×`** HBM cut), isolating outlier spikes to their local block.
2. **Dynamic-Exponent Non-Linear Codebooks:** Maps normalized `m_t` (signed) and `v_t` (unsigned) onto geometrically spaced codebooks spanning 6–7 orders of magnitude (`10^-7..1.0`), achieving uniform scale-invariant relative error instead of linear underflow.
3. **Strict Second-Moment Non-Underflow Guard:** Clamps any strictly positive `v_i > 0` to `>= q_min * s_b > 0`, guaranteeing **`0` second-moment underflows** and eliminating `1/eps` AdamW step-size explosions.

## Machine-Checked Lean 4 Theorem Inventory (`proofs.lean`)
**9 theorems** in pure Lean 4 core (`Init` only — zero `import Mathlib`, zero `sorry`, zero custom axioms):
1. `hbm_8bit_blockwise_exact_savings` — Exact `2B + 8 < 8B` bytes/block (`>3×`, approaching `4×`) for `B >= 256`.
2. `hbm_4bit_blockwise_exact_savings` — Exact `B + 8 < 8B` bytes/block (`>7×`, approaching `8×`) for `B >= 256`.
3. `blockwise_outlier_isolation_bound` — Isolates `(K - m) * B > 0` clean parameters from `m < K` outlier blocks.
4. `second_moment_strict_nonnegativity_and_nonunderflow` — Proves `0 < s * q_min <= s * q` for `s > 0, q >= q_min > 0`.
5. `linear_int8_underflow_counterexample` — Proves nearest-integer linear INT8 collapses `v` to `0` whenever `2 * v * 255 < s_max`.
6. `dynamic_exponent_relative_error_ceiling` — Uniform scale-invariant relative error ceiling `4 * err * M <= g`.
7. `adamw_ema_strict_positivity_invariant` — Inductive EMA strict positivity of `v_t` across all steps.
8. `block_size_metadata_overhead_monotonicity` — Per-parameter scale overhead `8 / B` decreases strictly with `B`.
9. `outlier_block_granularity_reduction` — Finer blocks strictly reduce outlier-corrupted parameters by `m * (B_large - B_small)`.

## Verified Metrics (`sim.py` / `verify.py`)
| Regime | Strategy | `B` | Bytes/Param | HBM Cut | Final Loss | vs. FP32 | `v_t` Underflows | Diverged? |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Dense Heavy-Tail | `fp32_adamw` | glob | `8.000` | `1.000×` | `0.130862` | `1.0000×` | `0` | No |
| Dense Heavy-Tail | **`blockopt_8bit`** | **`256`** | **`2.031`** | **`3.938×`** | **`0.131444`** | **`1.0044×`** | **`0`** | **No** |
| Dense Heavy-Tail | **`blockopt_8bit`** | **`2048`** | **`2.004`** | **`3.992×`** | **`0.138244`** | **`1.0564×`** | **`0`** | **No** |
| Dense Heavy-Tail | `blockopt_4bit` | `256` | `1.031` | `7.758×` | `0.426121` | `3.2563×` | `0` | No |
| Dense Heavy-Tail | `blockopt_4bit` | `2048` | `1.004` | `7.969×` | `1.534691` | `11.7276×` | `0` | No |
| Dense Heavy-Tail | `naive_linear_int8` | glob | `2.000` | `4.000×` | `INF` | `INF` | `8,164` | **Yes** |
| Dense Heavy-Tail | `naive_linear_4bit` | glob | `1.000` | `8.000×` | `INF` | `INF` | `8,180` | **Yes** |
| Sparse Heavy-Tail | `fp32_adamw` | glob | `8.000` | `1.000×` | `0.244617` | `1.0000×` | `0` | No |
| Sparse Heavy-Tail | **`blockopt_8bit`** | **`256`** | **`2.031`** | **`3.938×`** | **`0.275850`** | **`1.1277×`** | **`0`** | **No** |
| Sparse Heavy-Tail | `naive_linear_int8` | glob | `2.000` | `4.000×` | `INF` | `INF` | `1,269` | **Yes** |

## Reproduction Commands
```bash
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
python3 sim.py
```
