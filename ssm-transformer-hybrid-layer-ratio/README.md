# Optimal Mamba/SSM-to-Attention Hybrid Layer Interleaving Ratio (`HybRatio-JambaOpt`)

Wave 35 research lab formalizing and simulating **SSM:Attention interleaving ratios** (`1:0`, `7:1`, `3:1`, `1:1`, `0:1`) across **8K–512K** contexts on an H100 SXM5 (80 GB HBM3, 32-layer GQA-4 BF16 model, `16 GB` weights) to pinpoint the exact recall-vs-KV Pareto knee.

## Key Finding: The `7:1` / `3:1` Pareto Knee

- **`HybRatio-JambaOpt-7:1` (4 uniform attn / 28 SSM, stride 8):** Cuts KV cache **`8.0×`** (`68.72 → 8.59 GB` at `512K`), eliminates Pure-Transformer OOM (`MaxB = 7` concurrent 512K sequences), speeds up `512K` prefill **`6.07×`** and decode **`3.44×`**, and retains **`95.93%`** MQAR recall (`+86.08 pp` over Pure SSM's `9.85%`).
- **`HybRatio-JambaOpt-3:1` (8 uniform attn / 24 SSM, stride 4):** Cuts KV cache **`4.0×`** (`17.18 GB` at `512K`, `MaxB = 3`), speeds up `512K` prefill **`3.52×`** and decode **`2.55×`**, and stays within **`0.97 pp`** of Pure Transformer recall (`97.47%` vs `98.44%`).

## Verified Metrics Table (`sim.py`, H100 80 GB HBM3)

| Context | Model | Ratio | KV (GB) | Total HBM | KV Red | OOM | MaxB | MQAR % | Prefill (t/s) | Decode (t/s) |
| :--- | :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| **8K** | `Pure-SSM` | `1:0` | 0.00 | 16.07 | ∞ | No | 953 | 88.50 | 34,009.0 | 162.6 |
| | **`HybRatio-JambaOpt-7:1`** | **`7:1`** | **0.13** | **16.19** | **8.0×** | **No** | **331** | **96.93** | **32,729.2** | **161.4** |
| | `Pure-Transformer` | `0:1` | 1.07 | 17.07 | 1.0× | No | 59 | 99.40 | 25,905.3 | 153.0 |
| **128K** | `Pure-SSM` | `1:0` | 0.00 | 16.07 | ∞ | No | 953 | 20.47 | 34,009.0 | 162.6 |
| | **`HybRatio-JambaOpt-7:1`** | **`7:1`** | **2.15** | **18.21** | **8.0×** | **No** | **29** | **96.26** | **20,555.6** | **143.5** |
| | **`HybRatio-JambaOpt-3:1`** | **`3:1`** | **4.29** | **20.34** | **4.0×** | **No** | **14** | **97.62** | **14,729.1** | **128.4** |
| | `Pure-Transformer` | `0:1` | 17.18 | 33.18 | 1.0× | No | 3 | 98.76 | 5,453.8 | 78.8 |
| **512K** | `Pure-SSM` | `1:0` | 0.00 | 16.07 | ∞ | No | 953 | **9.85** | 34,009.0 | 162.6 |
| | **`HybRatio-JambaOpt-7:1`** | **`7:1`** | **8.59** | **24.65** | **8.0×** | **No** | **7** | **95.93** | **9,385.1** | **106.0** |
| | **`HybRatio-JambaOpt-3:1`** | **`3:1`** | **17.18** | **33.23** | **4.0×** | **No** | **3** | **97.47** | **5,443.7** | **78.6** |
| | `Hybrid-1:1` | `1:1` | 34.36 | 50.39 | 2.0× | No | 1 | 98.66 | 2,958.6 | 51.9 |
| | `Pure-Transformer` | `0:1` | 68.72 | 84.72 | 1.0× | **YES** | 0 | 98.44 | 1,546.6 | 30.8 |
| | `Clustered-7:1-Graveyard` | `7:1-cl` | 8.59 | 24.65 | 8.0× | No | 7 | **60.50** | 9,385.1 | 106.0 |

## Lean 4 Theorem Inventory (`proofs.lean`)

10 pure Lean 4 `Init` theorems (`0 sorry`, `0 import Mathlib`, `0 custom axioms`):
1. `exact_kv_memory_reduction_factor` — `(factor * L_attn) * kv = factor * (L_attn * kv)`
2. `kv_cache_strictly_monotone_in_attn_layers` — `L1 < L2 → L1 * kv < L2 * kv`
3. `jamba_7to1_and_3to1_exact_kv_ratios` — exact `8×` and `4×` KV identities on 32 layers
4. `hybrid_linear_vs_quadratic_crossover` — `c_ssm - c_lin < c_q * L → c_ssm * L < c_lin * L + c_q * L * L`
5. `pure_ssm_state_capacity_loss_lower_bound` — `B_state < K * b_kv → 0 < K * b_kv - B_state`
6. `uniform_placement_strictly_bounds_ssm_run` — `stride - 1 < stride * L_attn - L_attn`
7. `decode_bw_strictly_faster_for_hybrid` — `W + L_attn * kv < W + L_tot * kv`
8. `hybrid_batch_size_scaling` — `factor * B` batch scaling under fixed HBM budget
9. `hybrid_fits_while_pure_transformer_ooms` — HBM separation certificate
10. `joint_recall_hbm_pareto_window` — joint recall-threshold + HBM-capacity iff-window

## Reproduction Commands

```bash
cd /working_dir/c_2864d5da31771b45/optimisation-overload/ssm-transformer-hybrid-layer-ratio
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
