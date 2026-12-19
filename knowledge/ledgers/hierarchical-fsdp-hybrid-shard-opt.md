# Ledger: Exact HSDP Replica-Group Sizing Optimizer Under Rack-Scale Bandwidth Cliffs
- **Directory:** `hierarchical-fsdp-hybrid-shard-opt/`
- **Audit Section(s):** `Wave 53 — Exact HSDP Replica-Group Sizing Optimizer Under Rack-Scale Bandwidth Cliffs`
- **Verification Contract:** `python3 hierarchical-fsdp-hybrid-shard-opt/verify.py` (`PASS`)
- **Last Updated:** Wave 53 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Exact-HSDP-Cliff-Optimizer`** (`S*=64, R*=16`) | `[PROMISING]` | **`5243.32 ms`** step (**`6.50x`** vs F1 Flat-FSDP `34058.71 ms`), **`102.3x`** WAN cut (`4.10 GB` vs `419.59 GB/GPU`), `1.57e-16` FP64 relL2 | **Yes** (`<1e-13` FP64 parity; 10 Lean 4 theorems) | Breaks at `>250B` models where `S=64` exceeds `56 GB` available HBM |
| **`Overlapped-HSDP-Bucket-AR`** (`S*=64, B=16`) | `[PROMISING]` | **`4935.71 ms`** step (**`6.90x`** vs F1), hides **`93.75%`** of WAN AR (`20.51 ms` vs `328.12 ms` exposed comm) | **Yes** (`<1e-13` FP64 parity) | Breaks at tiny microbatches where backward compute window is shorter than WAN AllReduce |
| **`Flat-Global-FSDP`** (`S=1024, R=1`, F1) | `[NOT PROMISING]` | `34058.71 ms` step (`419.59 GB/GPU` over `12.5 GB/s` WAN cliff; `6.90x` slower than C2) | Yes | Forces all AllGather/ReduceScatter traffic over the `8x` rack-to-WAN cliff (`flat_fsdp_wan_wall_strictly_worse`) |
| **`Pure-DDP / NodeOnly-HSDP`** (`S=1 / S=8`, F2) | `[NOT PROMISING]` | Immediate OOM (`1120.0 GB` / `140.0 GB` > `56.0 GB` available HBM); `S=8` also sends `8.5x` more WAN bytes than `S*=64` | Yes | Violates HBM capacity threshold (`hbm_feasibility_threshold_70b`) |

## Reusable Verified Primitives (For Other Problems)
- **`optimize_exact_hsdp` (`hierarchical-fsdp-hybrid-shard-opt/simulator.py`)**: Exact divisor DP optimizing HSDP `(S*, R*)` under piecewise-constant hierarchical bandwidth cliffs and HBM capacity limits.
- **`wan_allreduce_volume_monotonic` & `flat_fsdp_wan_wall_strictly_worse` (`hierarchical-fsdp-hybrid-shard-opt/proofs.lean`)**: Machine-checked Lean 4.36.0 proofs of cross-rack WAN volume scaling and rack-aligned HSDP dominance.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Flat global FSDP (`S=1024, R=1`) sharding a 70B model uniformly across all 16 racks (`Flat-Global-FSDP`).
  - **`breaks_at`:** `8x` rack-to-WAN bandwidth cliff (`100 GB/s` intra-rack vs `12.5 GB/s` cross-rack WAN); forces `419.59 GB/GPU` of layer-by-layer AllGather/ReduceScatter across the WAN, stalling step time to `34058.71 ms` (`6.90x` slowdown).
  - **`salvage`:** FSDP sharding primitives remain optimal once scoped strictly to the intra-rack domain (`S*=64`) paired with inter-rack sharded AllReduce.
  - **`closeness`:** Viable only on non-blocking full-bisection fat-tree fabrics with zero rack-to-spine oversubscription (`B_wan == B_rack`).
- **`kind`:** `known_barrier`
  - **`strategy`:** Pure DDP (`S=1`) or intra-node-only HSDP (`S=8`) attempting to avoid inter-node FSDP entirely (`Pure-DDP-and-NodeOnly-HSDP`).
  - **`breaks_at`:** 70B parameter model (`1120 GB` total BF16+FP32 Adam state) on 80 GB HBM GPUs (`56 GB` state budget): `S=1` requires `1120 GB` and `S=8` requires `140 GB` — both OOM immediately.
  - **`salvage`:** Intra-node `S=8` HSDP works cleanly for `<=25B` models where `16*Psi/8 <= 56 GB`, though `S=64` still cuts cross-rack WAN AllReduce volume `8x`.
  - **`closeness`:** Revivable for 70B only with `>=192 GB` HBM3e GPUs (B200/GB200) or Grace-Blackwell NVLink-C2C optimizer offloading.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Overlapped-HSDP-Bucket-AR` with `nvlink-c2c-grace-blackwell-offload/` to fit 400B+ models inside a single 64-GPU rack without crossing the WAN cliff.
- [ ] Combine `Exact-HSDP-Cliff-Optimizer` with `straggler-mitigation-backup-workers/` so backup replica groups drop straggling racks cleanly.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 53 (Exact HSDP Replica-Group Sizing Optimizer):** `[Empirical Note — Promising]` `Exact-HSDP-Cliff-Optimizer` (`S*=64, R*=16`) + `Overlapped-HSDP-Bucket-AR` (`B=16`) cuts cross-rack WAN traffic `102.3x` (`4.10` vs `419.59 GB/GPU`), hides `93.75%` of WAN AllReduce (`20.51 ms` exposed), and speeds up 1024-GPU 70B steps `6.90x` (`4935.71` vs `34058.71 ms`, `1.57e-16` FP64 parity, 10 Lean 4 theorems verified). `[Empirical Note — Not Promising]` Flat global FSDP (`S=1024`) stalls at `34058.71 ms` on the WAN cliff, while Pure DDP (`S=1`) and Node-Only (`S=8`) OOM.
