# `gradient-compression-error-feedback-fp4` (`EF4-GradComp`)

Blockwise FP4 (`E2M1`, `B=32`, 8-bit shared block scale = `4.25 bits/param`) gradient compression in Ring AllReduce with local residual error-feedback accumulation (`v_i = g_i + e_i`, `q_i = Q_FP4(v_i)`, `e_i <- v_i - q_i`), pairing machine-checked pure Lean 4 `Init` proofs with deterministic NumPy distributed optimization benchmarks.

## Lean 4 Theorem Inventory (`proofs.lean` — 10 Pure `Init` Theorems, `0 Mathlib`, `0 sorry`, `0 axioms`)
1. `ef_single_step_conservation`: Single-step exact residual conservation `q + (g + e_prev - q) = g + e_prev`.
2. `ef_telescope_conservation`: Multi-step inductive telescoping conservation for arbitrary quantizer `Q : Int -> Int`: `sum(transmitted) + e_final = e_0 + sum(true_grads)`.
3. `multiworker_allreduce_conservation`: Exact ReduceScatter/AllReduce sum conservation across arbitrary `P` workers.
4. `contraction_residual_strict_decrease`: Strict residual decrease `e_next < v` for any $\delta$-contractive compressor (`0 < num <= den`, `v > 0`).
5. `contraction_geometric_decay`: Inductive geometric decay `d^k * e_k <= r^k * e_0` for zero-input residual contraction.
6. `bandwidth_4x_payload_vs_bf16`: Exact `4×` raw payload bit-width reduction (`16 * n = 4 * (4 * n)`).
7. `blockwise_fp4_bandwidth_bounds`: Exact blockwise compression bounds (`> 3.76×` at `B=32`, `> 3.93×` at `B=128` including 8-bit shared block scale).
8. `ring_allreduce_volume_dominance`: Strict `> 3×` (`3.76×`) per-worker Ring AllReduce communication volume reduction for all `P >= 2` workers.
9. `variance_reduction_blockwise_vs_tensorwise`: Strict variance-proxy reduction `m1^2 + m2^2 < 2 * m2^2` for blockwise vs tensorwise scaling under outlier blocks (`m1 < m2`).
10. `ef_beats_naive_clipping_bias`: Cumulative bias separation `e_final < T * r` proving bounded-residual error feedback beats naive clipping over horizon `T > M / r`.

## Verified Empirical Metrics (`sim.py`, `P = 8` Workers)

### Workload A: Ill-Conditioned Quadratic (`d = 256`, $\kappa = 1000$, `T = 800` steps)
| Method | Final Loss | Ratio vs BF16 | Bits/Param | Comm Reduction | 7B Ring AR (400G) | Conservation Max Err |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16_allreduce` | `10.3661` | `1.000×` | `16.00` | `1.00×` | `490.0 ms` | `1.54e+02` (BF16 round) |
| **`ef4_gradcomp`** | **`10.3866`** | **`1.002×`** | **`4.25`** | **`3.76×`** | **`130.2 ms`** | **`5.23e-11`** |
| `naive_fp4_no_ef` | `166.1565` | `16.029×` | `4.25` | `3.76×` | `130.2 ms` | `4.23e+03` |
| `topk_sparsification` | `188.0281` | `18.139×` | `4.00` | `4.00×` | `122.5 ms` | `7.29e+03` |

### Workload B: Distributed 2-Layer ReLU MLP (`32 -> 64 -> 4`, `2,372` params, `T = 500` steps)
| Method | Final Loss | Loss Gap vs BF16 | Accuracy | Bits/Param | Comm Reduction | Conservation Max Err |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16_allreduce` | `0.8012` | `+0.0000` | `70.8%` | `16.00` | `1.00×` | `1.13e-02` |
| **`ef4_gradcomp`** | **`0.8014`** | **`+0.0002`** | **`70.6%`** | **`4.25`** | **`3.76×`** | **`3.11e-14`** |
| `naive_fp4_no_ef` | `0.8379` | `+0.0367` | `66.7%` | `4.25` | `3.76×` | `2.10e+00` |
| `topk_sparsification` | `0.9553` | `+0.1541` | `57.8%` | `4.00` | `4.00×` | `2.38e+00` |

### Graveyard Diagnostics (`graveyard.md`)
- **Tensorwise vs. Blockwise FP4 (`100×` outlier):** Tensorwise zeroes **`100.0%`** of non-outlier coordinates (`1.0000` rel err) vs **`0.2029`** for blockwise `B=32` (`4.93×` lower error).
- **Stochastic Rounding (no EF) vs. `EF4-GradComp` (`T=200`, `60×` outlier):** **`22.96×`** higher mean-gradient error (`0.1417` vs `0.0062`).

## Reproduction Commands
```bash
cd /working_dir/c_2864d5da31771b45/optimisation-overload/gradient-compression-error-feedback-fp4
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
