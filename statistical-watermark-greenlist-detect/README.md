# `statistical-watermark-greenlist-detect` (`GreenDetect-WM`)

**Wave 34 Research Lab** — Statistical LLM watermarking detection power vs. perplexity distortion, comparing entropy-adaptive `GreenDetect-WM` and distortion-free Gumbel/Aaronson watermarking against Fixed High-Delta KGW, Low-Entropy Collapse, and Unwatermarked baselines under `0%–40%` token substitution attacks.

## Technical Overview
1. **Entropy-Adaptive Gating (`H_floor = 0.80 nats`):** Below `H_floor` (factual/code tokens), `GreenDetect-WM` disables KGW logit bias (`delta = 0`) and falls back to distortion-free Gumbel-max, guaranteeing **`1.0000×` low-entropy perplexity** (`0.00%` distortion). Above `H_floor` (prose tokens), it applies moderate KGW green-list bias (`delta = 2.8, gamma = 0.25`) and restricts the z-test to high-entropy positions.
2. **Distortion-Free Gumbel/Aaronson Watermarking:** Selects `argmax_v (log p_v - log(-log u_v))` using secret context-keyed `u_v ~ Uniform(0, 1)`, preserving exact marginal distribution `P(x_t = v) = p_v` (`1.0000×` overall & low-entropy PPL) while yielding strong `Gamma(T, 1)` test z-scores.

## Machine-Checked Lean 4 Theorem Inventory (`proofs.lean`)
**9 theorems** in pure Lean 4 core (`Init` only — zero `import Mathlib`, zero `sorry`, zero custom axioms):
1. `null_expectation_and_variance_max_bound` — Exact H0 mean/variance bounds and `4 * g * (D - g) <= D^2` (`gamma(1-gamma) <= 1/4`).
2. `hoeffding_exponent_strict_monotonicity` — Hoeffding/Chernoff exponent `2 * m^2 * T` strictly increases in both `T` and margin `m`.
3. `z_score_squared_grows_with_length` — Detection power `T * m^2` strictly increases in token length `T`.
4. `greenlist_boost_strict_monotonicity_in_delta` — Cross-multiplied proof that `p'_G(delta)` is strictly increasing in `e^delta`.
5. `greenlist_boost_strictly_above_null` — Any positive bias `e^delta > 1` strictly boosts green probability above `p_G`.
6. `paraphrase_edit_survival_bound` — Surviving green count `S - c * E` stays strictly above `mu0` whenever `c * E < S - mu0`.
7. `paraphrase_attack_break_threshold` — Exact `breaks_at` cliff: once `S - mu0 <= c * E`, worst-case green count drops `<= mu0`.
8. `entropy_gate_zero_distortion_low_entropy` — `delta = 0` (`a = 1`) preserves exact unwatermarked probabilities.
9. `bigram_vs_unigram_edit_amplification` — Bigram context hash (`c = 2`) loses strictly `E` more tokens than unigram (`c = 1`).

## Verified Metrics (`sim.py` / `verify.py`, `T = 200`, `gamma = 0.25`, `FPR = 1e-3`)
| Edit % | `GreenDetect` `z` | `GreenDetect` TPR | `GreenDetect` Low-Ent PPL | Fixed KGW `z` | Fixed KGW Low-Ent PPL | Gumbel `z` | Gumbel TPR | Low-Ent Collapse TPR | Unwatermarked TPR |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0%` | **`15.69`** | **`100.0%`** | **`1.0000×`** | `18.37` | `8.1079×` | `37.98` | `100.0%` | `6.0%` | `0.0%` |
| `10%` | **`14.02`** | **`100.0%`** | **`1.0000×`** | `16.49` | `8.7778×` | `34.07` | `100.0%` | `4.0%` | `0.0%` |
| `20%` | **`12.55`** | **`100.0%`** | **`1.0000×`** | `14.51` | `8.2901×` | `30.16` | `100.0%` | `0.0%` | `0.0%` |
| `30%` | **`11.09`** | **`100.0%`** | **`1.0000×`** | `12.85` | `8.6397×` | `26.56` | `100.0%` | `2.0%` | `0.0%` |
| `40%` | **`9.62`** | **`100.0%`** | **`1.0000×`** | `11.20` | `8.5331×` | `22.95` | `100.0%` | `0.0%` | `0.0%` |

## Reproduction Commands
```bash
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
python3 sim.py
```
