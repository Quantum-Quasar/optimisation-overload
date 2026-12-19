# `kv-cache-per-channel-asymmetric-int2` — KIVI-Style Per-Channel Key + Per-Token Value Asymmetric INT2 KV Quantization (`AsymKIVI-INT2`)

**Wave 24 Research Lab** (`optimisation-overload`)

## Technical Overview

`AsymKIVI-INT2` exploits the structural asymmetry of Transformer KV caches:
- **Keys (`K`)** exhibit persistent channel-wise outliers with large nonzero channel biases $\mu_c \in [\pm 7, \pm 12]$. Quantizing Keys **per-channel** (along the sequence axis, group size `g = 64`) with **asymmetric INT2** (`(scale, zero_point)` in FP16) isolates outlier channels and achieves exact zero-point shift invariance.
- **Values (`V`)** lack persistent channel outliers and are quantized **per-token** (along the head-dim axis, `g = 64`) with asymmetric INT2.
- **Streaming FP16 Residual Buffer (`R = 128`)** keeps the newest `128` tokens in exact FP16 for local-window attention fidelity and group-aligned per-channel flushing, amortizing its overhead to `0.013` bits/elem at `128K` context.

## Verified Metrics (`sim.py`, `seed = 42`, `d = 128`, `g = 64`, `R = 128`)

| Method | Eff Bits (`4K` / `128K`) | Compression (`4K` / `128K`) | Logit MAE | Logit MaxErr | Attn TVD | Output CosSim |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `FP16-KV` | `16.00` / `16.00` | `1.00x` / `1.00x` | `0.0000` | `0.0000` | `0.0000` | `1.0000` |
| `Sym-INT4-KV` | `4.62` / `4.26` | `3.47x` / `3.75x` | `0.1988` | `1.4920` | `0.1005` | `0.9650` |
| `PerToken-Key-INT2` | `2.92` / `2.51` | `5.48x` / `6.37x` | `0.9617` | `5.3381` | `0.2639` | `0.5978` |
| `Sym-INT2-KV` | `2.68` / `2.26` | `5.97x` / `7.07x` | `0.7385` | `2.5984` | `0.1159` | `0.8575` |
| **`AsymKIVI-INT2`** | **`2.92` / `2.51`** | **`5.48x` / `6.37x`** | **`0.1140`** | **`0.6240`** | **`0.0572`** | **`0.9015`** |

- **8.44x lower** logit MAE and **4.62x lower** attention TVD than `PerToken-Key-INT2` (`0.9015` vs `0.5978` cosine similarity).
- **6.48x lower** logit MAE than `Sym-INT2-KV`.
- **1.70x smaller** KV cache at `128K` than `Sym-INT4-KV` (`6.37x` vs `3.75x`) with **1.74x lower** logit MAE and **1.76x lower** TVD.

## Lean 4 Theorem Inventory (`proofs.lean` — 9 Pure `Init` Theorems, 0 Mathlib, 0 `sorry`, 0 Axioms)

1. `asymmetric_quant_step_bound`: Exact nearest-grid rounding error bound `2 * err <= step`.
2. `int2_asymmetric_vs_symmetric_step_dominance`: Asymmetric INT2 shrinks biased-channel range by `>2x` vs symmetric INT2.
3. `kivi_compression_ratio_with_residual`: Exact bit-accounting proof that `AsymKIVI-INT2` + FP16 residual buffer `R` strictly compresses below FP16 for all `L > R`.
4. `residual_buffer_amortization_monotone`: Fractional residual buffer overhead `R / L` monotonically decreases with context length `L`.
5. `per_channel_outlier_isolation_inequality`: Per-channel Key quantization strictly lowers aggregate step scale vs per-token Key quantization under channel outliers.
6. `zero_point_shift_invariance`: Constant channel bias `c` leaves dynamic range `hi - lo` and relative offset `x - lo` bit-exact invariant.
7. `attention_logit_error_dominance`: Tighter per-channel Key error yields strictly tighter attention logit error bound `Q_norm * E_pc < Q_norm * E_pt`.
8. `asym_kivi_int2_beats_sym_int4_memory`: At `g = 64`, `AsymKIVI-INT2` (`2.50` bits/elem) strictly beats `Sym-INT4` (`4.25` bits/elem) and `FP16` (`16.00` bits/elem).
9. `tiny_group_metadata_bloat_inversion`: Tiny group `g = 4` bloats `AsymKIVI-INT2` to `10.0` bits/elem, strictly worse than `Sym-INT4`.

## Reproduction Commands

```bash
cd /working_dir/c_2864d5da31771b45/optimisation-overload/kv-cache-per-channel-asymmetric-int2
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
