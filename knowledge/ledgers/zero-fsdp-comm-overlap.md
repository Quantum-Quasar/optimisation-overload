# Ledger: FSDP2 / ZeRO-3 / ZeRO++ Hierarchical Sharding, Quantized Communication & Optimal Bucket-Size Overlap
- **Directory:** `zero-fsdp-comm-overlap/`
- **Audit Section(s):** `Section 4.5, 4.6`
- **Verification Contract:** `python3 zero-fsdp-comm-overlap/verify.py` (`PASS`)
- **Last Updated:** Loop 7 / Wave 11 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Novel Algorithm 1: `OptBucket-FSDP` (Exact Alpha-Beta Bucket Solver)** | `[PROMISING]` | Strictly `>= 1.0000x` over PyTorch `25 MiB` default across all 18 configs (`N=8..2048`); **1.0827x** (7B H100 N=2048), **1.0947x** (70B H100 N=2048), **1.0980x** (405B H100 N=2048), **1.1519x** (405B B200 N=2048); **9.52x–14.42x** vs `0.25 MiB` unbucketed, **1.30x–1.36x** vs full-model single bucket | Exact closed-form global optimum (Lean 4 AM-GM proved; `<0.2%` vs 200-pt grid) | Globally convex 2-stage pipeline makespan; capped cleanly by HBM double-buffer headroom `B <= B_max` |
| **Novel Algorithm 2: `TopoHSDP-Q` (Topology-Aware Adaptive Hierarchical Sharding + Selective Quant)** | `[PROMISING]` | **48.75% MFU** on 70B H100 N=512..2048 (**+4.72 to +4.78 pp** vs HSDP-ZeRO1, **2.84x–2.88x** vs global ZeRO-3); **+23.64 to +31.57 pp** on 405B H100 N=128..512 (where HSDP/ZeRO++ OOM); **48.75% MFU** (**+12.95 to +14.08 pp** vs ZeRO++, **3.29x–3.44x** vs ZeRO-3) on 405B B200 N=128..2048 | Exact HBM feasibility (`0` OOM); lossy comms bounded to `RelMSE <= 2.7e-4` (SNR `> 40 dB`) | Jointly optimizes `(S_intra, S_inter, S_opt, q_ag, q_rs, hpZ, B*)` on `< 120` lattice points in `< 1 ms` |
| **HSDP / HSDP-ZeRO1 (Intra-node ZeRO-3 + Inter-node DDP/ZeRO-1)** | `[MIXED]` | Cuts inter-node volume **~12x** vs global ZeRO-3 (34.7–35.1 GB vs 422.5–423.1 GB on 70B), lifting 70B H100 N=512 MFU `17.18% -> 44.02%` (HSDP-ZeRO1) | Bitwise BF16 exact (no comm quant) | Classic HSDP (`S_opt=8`) OOMs on 70B/405B H100 (`>80 GiB`); HSDP-ZeRO1 OOMs on 405B H100/B200 (`>80/192 GiB`) |
| **ZeRO++ (`qZ` + `hpZ` + `qG`)** | `[MIXED]` | Lifts 70B H100 N=512 MFU `17.18% -> 38.57%` and 405B B200 N=2048 `14.19% -> 34.67%` when HBM headroom is abundant | Approximate (`INT8` AG/RS) | Blind `hpZ` secondary weight shard (`+47.25 GiB` on 405B, `+8.21 GiB` on 70B) triggers strict OOM whenever base HBM headroom `< 10%` |
| **Flat Global FSDP2 / ZeRO-3 over 400G IB (`B_micro=1`)** | `[NOT PROMISING]` | Transfers **422.5–423.1 GB/step** inter-node on 70B H100 N=512..2048, exposing **6.61–6.75 s** comm stalls and collapsing MFU to **16.94%–17.18%** (**2.84x–2.88x** slower than `TopoHSDP-Q`) | Bitwise BF16 exact | Strictly bandwidth-bound over 400G IB until `B_micro >= 3` |
| **Unbucketed Tiny Per-Param Comms (`0.25 MiB`) & Giant Full-Model Single Bucket** | `[NOT PROMISING]` | Tiny `0.25 MiB` slows step time by **9.52x–14.42x** (`alpha` latency explosion); giant full-model bucket slows step time by **1.30x–1.36x** (zero backward overlap) | Bitwise BF16 exact | Violates both sides of the convex `OptBucket-FSDP` trade-off |
| **Naive INT4 ReduceScatter (No Error Feedback / No FP32 Accum)** | `[NOT PROMISING]` | MC `RelMSE = 0.924` (analytical `3.36`, SNR `+0.34 dB`) at `N=64`; `RelMSE = 1.048–1.324` (SNR `-0.21` to `-1.22 dB`) at `N=128..256` | Lossy — gradient variance blowup | Ring re-quantization errors compound linearly `(N - 1) * v_q(4)` |
| **ZeRO++ `hpZ` Secondary Sharding Under Tight HBM (`< 10%` Headroom)** | `[NOT PROMISING]` | Immediate OOM on 405B H100 N=128 (`72.21 -> 119.46 GiB`), 70B H100 N=32 B=7 (`75.85 -> 84.06 GiB`), and 405B B200 N=64 B=9 S=2048 (`179.96 -> 227.20 GiB`) | Exact HBM violation (Lean 4 proved) | Violates `M_base + M_hpz <= M_cap` whenever headroom `< M_hpz` |

## Reusable Verified Primitives (For Other Problems)
- **`OptBucket-FSDP` Closed-Form Convex Solver (`zero-fsdp-comm-overlap/algorithms.py::solve_opt_bucket_fsdp`)**: Exact global minimizer $B^* = \operatorname{clip}(\min(\frac{\alpha M}{T_{\text{bwd}} - \beta M}, M\sqrt{\alpha / T_{\text{bwd}}}), B_{\min}, B_{\max})$ for any 2-stage compute/comm pipeline (reusable in PP/TP/EP/CP overlap labs).
- **`TopoHSDP-Q` Topology-Quantization Lattice Optimizer (`zero-fsdp-comm-overlap/algorithms.py::solve_topo_hsdp_q`)**: Jointly selects intra/inter-node sharding, optimizer sharding, selective FP8/INT8 AllGather + hierarchical FP32-accumulated INT8 ReduceScatter, and `OptBucket-FSDP` bucket size under strict HBM and gradient SNR guardrails.
- **Lean 4 Machine-Checked Distributed Systems Theorems (`zero-fsdp-comm-overlap/proofs.lean`)**: Pure Lean 4.36.0 core proofs (`0 sorry`, `0 custom axioms`) of `zero_memory_strict_hierarchy`, `hsdp_internode_volume_reduction`, `hsdp_internode_beats_single_zero3_collective`, `alpha_beta_bucket_amgm_lower_bound`, `alpha_beta_bucket_amgm_equality`, `overlap_hiding_sufficiency`, and `hpz_oom_trigger_theorem`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Flat global FSDP2 / ZeRO-3 sharding across all `N = 512..2048` GPUs over 400G NDR InfiniBand at small micro-batch (`B_micro = 1`, `S = 4096`).
  - **`breaks_at`:** `B_micro < 3` on LLM-70B H100 400G IB (`BW_inter = 45 GB/s` vs `BW_intra = 450 GB/s`): global ZeRO-3 pushes `422.5–423.1 GB/step` across IB, exposing `6.61–6.75 s` of unhidden comm stalls and collapsing MFU to `16.94%–17.18%` (vs `48.75%` `TopoHSDP-Q`).
  - **`salvage`:** Intra-node ZeRO-3 (`S_intra = 8`) over 450 GB/s NVLink remains 100% hidden and forms the inner tier of `TopoHSDP-Q`.
  - **`closeness`:** Revives when `B_micro >= 3` (or gradient accumulation with no-sync micro-steps) or when inter-node fabric scales to `>= 200 GB/s` per GPU (NVL72 domain).

- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Unbucketed per-parameter collectives (`B = 0.25 MiB`) or giant single-bucket full-model collectives (`B = M_total`) during backward pass.
  - **`breaks_at`:** Below `B_cross` / `B_conv`, tiny `0.25 MiB` buckets trigger `K = 50k–3M` NCCL launches, inflating step time by **9.52x–14.42x**; above `B*`, giant full-model buckets expose the entire collective at the tail, inflating step time by **1.30x–1.36x**.
  - **`salvage`:** Exact 2-stage flow-shop makespan `max(T_bwd + alpha + beta*B, beta*M + (T_bwd/M)*B + (M*alpha)/B)` directly yields the optimal `OptBucket-FSDP` bucket size `B*`.
  - **`closeness`:** Static `25 MiB` default is only near-optimal on single-node `N=8` compute-bound runs (`1.0000x–1.0002x`); at `N >= 128` on 70B/405B it lags `OptBucket-FSDP` by `5.9%–15.2%`.

- **`kind`:** `counterexample`
  - **`strategy`:** Naive INT4 ring ReduceScatter re-quantizing gradients at every hop without error feedback or FP32 accumulation.
  - **`breaks_at`:** `N >= 64` reduction ranks under heavy-tailed LLM gradients (1% 8x outliers, `seed=42`): Monte Carlo `RelMSE` hits **0.924** (analytical **3.36**, SNR `+0.34 dB`) at `N = 64` and **1.048–1.324** (SNR `-0.21` to `-1.22 dB`) at `N = 128..256`, destroying gradient signal.
  - **`salvage`:** Blockwise INT8 quantization with one-shot per-rank quantization and hierarchical FP32 accumulation (`TopoHSDP-Q`) retains `2x` wire bandwidth savings while keeping `RelMSE <= 1.4e-5` (SNR `48.6–57.7 dB`) up to `N = 512..2048`.
  - **`closeness`:** INT4 gradient compression requires error-feedback residual buffers + hierarchical FP32 reduction + Hadamard/outlier rotation to stay below `1%` MSE at `N >= 64`.

- **`kind`:** `hardware_wall`
  - **`strategy`:** Unconditional ZeRO++ secondary weight sharding (`hpZ`) caching a local-node parameter copy in HBM to avoid inter-node backward AllGather.
  - **`breaks_at`:** Any training regime where base HBM headroom `< 10%` (`M_cap - M_base < M_hpz`): overflows 80 GiB H100 on 405B `N=128 B=1` (`72.21 -> 119.46 GiB`, `+47.25 GiB hpZ`) and 70B `N=32 B=7` (`75.85 -> 84.06 GiB`, `+8.21 GiB`), and overflows 192 GiB B200 on 405B `N=64 B=9 S=2048` (`179.96 -> 227.20 GiB`).
  - **`salvage`:** `hpZ` is strictly beneficial when `M_cap - M_base >= M_hpz + margin` (e.g., 405B H100 `N=2048`, where `TopoHSDP-Q` selectively enables `hpZ` to reach `48.75%` MFU).
  - **`closeness`:** Safe whenever `TopoHSDP-Q` gates `hpZ` on the exact HBM feasibility constraint `M_base + M_hpz + 2*B* <= (1 - margin) * M_cap`.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `TopoHSDP-Q` to 3D/4D hybrid parallelism (TP + PP + CP + HSDP) to co-optimize NVL72 rack domains (`G = 72`).
- [ ] Formalize stochastic error-feedback INT4 ReduceScatter contraction bounds in Lean 4 using rational/fixed-point arithmetic.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.5:** `[Empirical Note — Promising]` Exact closed-form `OptBucket-FSDP` (Lean 4 AM-GM verified) strictly beats PyTorch's static `25 MiB` bucket across `N = 8..2048` GPUs (up to **1.1519x** on 405B B200 `N=2048`, **1.0947x** on 70B H100 `N=2048`), while `TopoHSDP-Q` reaches the **48.75% MFU** compute ceiling on 70B/405B (**2.84x–3.44x** faster than flat global ZeRO-3 at `B_micro=1`) with `0` OOM and gradient `RelMSE <= 2.7e-4`.
- **Section 4.6:** `[Empirical Note — Not Promising / Falsified]` Flat global ZeRO-3 over 400G IB at `B_micro=1` collapses to `16.94%–17.18%` MFU (`N=512..2048`), naive INT4 ReduceScatter without FP32 accumulation suffers gradient variance blowup (`RelMSE >= 0.924`, SNR `<= 0.34 dB`) at `N >= 64`, and unconditional ZeRO++ `hpZ` triggers strict OOM whenever base HBM headroom is `< 10%`.
