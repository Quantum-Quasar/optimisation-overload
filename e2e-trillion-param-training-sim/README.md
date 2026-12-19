# End-to-End Trillion-Parameter MoE+Dense LLM Training Simulator (`Trillion5D-ParetoSim`)

Formal Lean 4 verification and quantitative NumPy/SciPy cluster simulator composing **5D parallelism (`DP/FSDP2 + TP + SP + PP + EP`)**, **BF16 / FP8 / NVFP4 rooflines**, **Async RDMA checkpointing (Young-Daly interval)**, and **SciPy log-normal extreme-value straggler tail latency** into a unified MFU, goodput, and `$/1M tokens` Pareto optimizer across **16K–98K (~100K) GPU clusters** for a `1.02T`-parameter MoE+Dense LLM (`128` layers, `256` experts, `top_k = 8`, `68B` active params).

## Architecture & Pareto Insights
1. **NVL72-Contained 5D Topology (`TP=4, PP=8, EP=16, SP=True, FSDP2`)**: Keeps `TP * EP = 64 <= 72` strictly inside the `1,800 GB/s` NVLink domain, holding exposed communication to `5.4%` (FP8) and `12.3%` (NVFP4) while avoiding `TP=32` RDMA spill (`81.5%` comm!).
2. **Interleaved 1F1B (`v=4`) + Async RDMA Checkpointing + Straggler Mitigation**: Cuts pipeline bubble to `17.9%` (vs `49.6%` at `PP=64`), keeps 98K-GPU cluster availability at **`97.1%`** (vs `83.0%` for sync checkpointing), and tames extreme-value barrier tail latency.
3. **Pareto Frontier at 98,304 GPUs**:
   - **`Trillion5D-FP8`**: Highest native MFU (**`50.7%`**, `2,282 EffTFLOPS/GPU`, `549.92M tok/s`, **`$0.174/1M tok`**).
   - **`Trillion5D-NVFP4`**: Global cost & throughput optimum (**`3,611 EffTFLOPS/GPU`**, **`870.09M tok/s`**, **`$0.110/1M tok`** — **`5.09x`** cheaper and **`5.10x`** higher goodput than `BF16-Sync-1F1B`).

## Lean 4 Formal Theorem Inventory (`proofs.lean`)
9 pure Lean 4 `Init` theorems (**zero** `import Mathlib`, **zero** `sorry`, **zero** custom `axiom`s):

| # | Theorem | Formal Guarantee |
|---|---|---|
| 1 | `parallelism_5d_gpu_conservation` | `TP * PP * DP = N` with `DP = DP_moe * EP` strictly conserves `TP * PP * DP_moe * EP = N`. |
| 2 | `pipeline_1f1b_bubble_bound_and_monotonicity` | 1F1B bubble is `<= 10%` when `M >= 9(P - 1)` and strictly decreases as microbatches `M` increase. |
| 3 | `interleaved_1f1b_bubble_reduction` | Virtual interleaving (`v >= 2`) strictly reduces pipeline bubble vs standard 1F1B. |
| 4 | `compute_comm_overlap_exposure_bound` | Overlapped step time `max(T_comp, T_comm) < T_comp + T_comm` whenever both are positive. |
| 5 | `async_rdma_checkpoint_goodput_dominance` | Smaller async RDMA checkpoint stall `t_async < t_sync` strictly increases cluster goodput. |
| 6 | `fp8_nvfp4_roofline_compute_speedup` | `T_NVFP4 <= T_FP8 <= T_BF16` with strict speedup `F/(4R) < F/R` for `F >= 4R`. |
| 7 | `straggler_tail_mitigation_gain` | Reducing straggler tail (`tail_mit < tail_raw`) strictly increases synchronous barrier throughput. |
| 8 | `fsdp2_hbm_memory_feasibility` | Sharding `totalMemGB` across `S = TP * PP * DP` GPUs fits inside `hbmLimitGB` when `totalMemGB <= S * hbmLimitGB`. |
| 9 | `cost_per_token_pareto_dominance` | Strictly higher effective goodput `G_A > G_B` at fixed cluster cost `C` strictly lowers `$/token`. |

## Verified Headline Metrics (`sim.py`, 1.02T MoE+Dense, `N = 98,304` GPUs)

| Configuration | Eff MFU | Eff TFLOPS/GPU | Comm Exp | Bubble | Avail | Goodput | **$/1M Tokens** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `BF16-Sync-1F1B` | `31.5%` | `709` | `6.4%` | `30.4%` | `83.0%` | `170.76M tok/s` | `$0.560` |
| `TP32-RDMA-Spill` | `7.7%` | `346` | `81.5%` | `2.7%` | `97.1%` | `83.34M tok/s` | `$1.147` |
| `PP64-BubbleCliff` | `29.2%` | `1,313` | `6.1%` | `49.6%` | `97.1%` | `316.29M tok/s` | `$0.302` |
| `FP8-Sync-Unmitig` | `38.0%` | `1,711` | `7.7%` | `9.9%` | `83.0%` | `412.15M tok/s` | `$0.232` |
| **`Trillion5D-FP8`** | **`50.7%`** | `2,282` | **`5.4%`** | `17.9%` | **`97.1%`** | `549.92M tok/s` | `$0.174` |
| **`Trillion5D-NVFP4`** | `40.1%` | **`3,611`** | `12.3%` | `17.9%` | **`97.1%`** | **`870.09M tok/s`** | **`$0.110`** |

Across `16,384` -> `98,304` GPUs, `Trillion5D-NVFP4` scales from `148.57M tok/s` (`$0.107/1M tok`) to `870.09M tok/s` (`$0.110/1M tok`) — **`97.6%` weak-scaling cost efficiency** across a `6x` cluster expansion.

## Reproduction Commands
```bash
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
