# `MemTier-DecodeTCO`: HBM3e vs GDDR7 vs LPDDR5x Decode Roofline & TCO/Token Crossover

Exact bandwidth-vs-capacity-vs-cost decode roofline and `$/M-tokens` TCO crossover framework comparing **HBM3e (`8.0 TB/s`, `192 GB`, `$4.50/hr`)**, **GDDR7 (`1.8 TB/s`, `32 GB`, `$0.65/hr`)**, and **LPDDR5x (`512 GB/s`, `256 GB`, `$0.15/hr`)** across **7B / 70B / 405B** Llama-3-class GQA models, quantization formats (**FP16 / FP8 / INT4 / INT2**), and batch sizes **`B = 1..128`** (`L = 4096`, interactive decode SLO `TPOT <= 50.0 ms`).

## Architecture & Key Finding

No single memory tier dominates across the decode roofline. `MemTier-DecodeTCO` partitions workloads into three exact Pareto-optimal regimes:

1. **LPDDR5x (`$0.293 / TB/s·hr`, `256 GB/chip`)** — Wins low-bandwidth interactive decode (`7B INT4 B=1..64`, `70B INT2 B=1`) saving up to **47.9%** vs HBM3e, and dominates **offline/relaxed-SLO batch serving** even at 405B INT4 (`$0.747/M` vs HBM3e `$1.435/M`). Breaks at the `512 GB/s` bandwidth wall (`70B INT4 B=1` hits `85.0 ms > 50 ms`).
2. **GDDR7 (`$0.361 / TB/s·hr`, `32 GB/chip`)** — Wins mid-size interactive decode (`7B FP8/FP16`, `70B INT4 B=1..16`, `70B FP8 B=32`, `405B INT4 B=1`), saving up to **35.7%** vs HBM3e where LPDDR5x misses the 50 ms SLO. Breaks at the `32 GB` capacity wall + PCIe Gen5 TP sharding cliff.
3. **HBM3e (`$0.563 / TB/s·hr`, `192 GB/chip`)** — Wins high-batch and frontier-model interactive decode (`70B INT4 B=128`, `70B FP16 B=32`, `405B INT4 B=32`, `405B FP8 B=64`). On `70B INT4 B=128`, HBM3e is **19.6% cheaper** than GDDR7 (`$0.180/M` vs `$0.224/M`) because GDDR7 incurs 8-chip PCIe all-reduce overhead; on batched 405B, GDDR7 OOMs (`>8 chips/node`).

Across the 14-point interactive matrix (`L = 4096`), `MemTier-DecodeTCO` achieves **22.6% mean per-workload TCO savings** (up to **47.9%** max) vs a naive HBM3e-only fleet with **100% SLO compliance**.

## Verified Metrics Table (`L = 4096`, Interactive SLO `TPOT <= 50.0 ms`)

| Model | Quant | Batch `B` | HBM3e `$/M` (TPOT) | GDDR7 `$/M` (TPOT) | LPDDR5x `$/M` (TPOT) | Winner |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| 7B | INT4 | 1 | \$0.718 (0.6 ms) | \$0.461 (2.6 ms) | \$0.374 (9.0 ms) | **LPDDR5x** |
| 7B | INT4 | 16 | \$0.093 (1.2 ms) | \$0.060 (5.3 ms) | \$0.048 (18.6 ms) | **LPDDR5x** |
| 7B | INT4 | 64 | \$0.062 (3.2 ms) | \$0.040 (14.0 ms) | \$0.032 (49.3 ms) | **LPDDR5x** |
| 7B | FP8 | 64 | \$0.072 (3.7 ms) | \$0.046 (16.4 ms) | \$0.037 (57.6 ms)* | **GDDR7** |
| 7B | FP16 | 16 | \$0.269 (3.4 ms) | \$0.173 (15.3 ms) | \$0.140 (53.8 ms)* | **GDDR7** |
| 70B | INT2 | 1 | \$3.462 (2.8 ms) | \$2.223 (12.3 ms) | \$1.803 (43.3 ms) | **LPDDR5x** |
| 70B | INT4 | 1 | \$6.797 (5.4 ms) | \$5.519 (15.3 ms) | \$3.540 (85.0 ms)* | **GDDR7** |
| 70B | INT4 | 16 | \$0.545 (7.0 ms) | \$0.422 (18.7 ms) | \$0.284 (108.9 ms)* | **GDDR7** |
| 70B | INT4 | 128 | \$0.180 (18.4 ms) | \$0.224 (19.8 ms) | \$0.094 (288.0 ms)* | **HBM3e** |
| 70B | FP8 | 32 | \$0.545 (13.9 ms) | \$0.494 (21.9 ms) | \$0.284 (217.9 ms)* | **GDDR7** |
| 70B | FP16 | 32 | \$1.117 (14.3 ms) | \$1.133 (25.1 ms) | \$0.567 (435.8 ms)* | **HBM3e** |
| 405B | INT4 | 1 | \$39.663 (15.9 ms) | \$38.767 (26.8 ms) | \$20.202 (484.8 ms)* | **GDDR7** |
| 405B | INT4 | 32 | \$1.435 (18.4 ms) | OOM (>node) | \$0.747 (286.9 ms)* | **HBM3e** |
| 405B | FP8 | 64 | \$1.462 (18.7 ms) | OOM (>node) | \$0.762 (292.4 ms)* | **HBM3e** |

*\* Indicates `TPOT > 50.0 ms` interactive SLO violation.*

## Lean 4 Formal Theorem Inventory (`proofs.lean` — Pure `Init`, 10 Theorems)

1. `ridge_point_mul_bw_eq_flops` — Exact roofline ridge-point identity (`I* · BW = Peak_FLOPs`).
2. `ridge_point_monotone_in_flops` — Higher peak FLOPs at fixed bandwidth raises the ridge point `I*`.
3. `decode_mem_latency_monotone_bytes` — Memory-bound decode latency is monotone in bytes read.
4. `decode_mem_latency_antitone_bw` — Higher memory bandwidth reduces decode memory-bound latency.
5. `quantization_bandwidth_multipliers` — Exact `2×` (FP8), `4×` (INT4), and `8×` (INT2) weight-byte reductions vs FP16.
6. `tco_per_token_crossover_iff` — Exact `$/token` crossover condition in the memory-bound regime (`cost1 · bw2 < cost2 · bw1`).
7. `memtier_bw_cost_ordering` — Verified bandwidth-cost ordering across the 3 tiers (`LPDDR5x < GDDR7 < HBM3e`).
8. `batch_compute_bound_crossover` — Monotonicity of the batch-size compute-bound transition once `2 · B · P > I* · W`.
9. `capacity_wall_gddr7_70b_fp16` — Proves 4× 32 GB GDDR7 chips (`128 GB`) cannot hold 70B FP16 weights (`140 GB`), forcing `TP=8`.
10. `slo_wall_lpddr5x_70b_int4` — Proves single-chip `512 GB/s` LPDDR5x violates the `50 ms` TPOT SLO on 70B INT4 (`35 GB`) even at 100% bandwidth efficiency.

## Reproduction

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
