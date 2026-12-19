# Zero-Stall Async GPU→Host→RDMA Peer-Memory Checkpointing (`ZeroStall-RDMACkpt`)

Wave 31 research lab formalizing and simulating double-buffered pinned host staging + 3-way cross-rack RDMA peer-memory replication to eliminate checkpoint stalls during frequent checkpointing (every `10–50` steps) across **1K–100K GPUs**.

## Mechanism

1. **Double-Buffered Pinned Host Staging (`2 × 16 GB = 32 GB/GPU`):** Training pauses only `30 ms` for a copy-on-write / CUDA-event handoff into the idle pinned buffer, then resumes immediately while PCIe Gen5 D2H (`50 GB/s`, `0.32 s`) runs asynchronously.
2. **Throttled Cross-Rack RDMA Peer Replication (`R = 3`):** Two remote rack peers receive `16 GB` shards over background NDR InfiniBand (`18 GB/s` throttled budget, `1.78 s`), keeping total async drain at **`2.098 s`** — `O(1)` in cluster size `N` and completely hidden inside `10–50` step windows (`20–100 s`).
3. **In-Memory Peer Recovery (`18 s`):** Any single- or dual-node failure (`f < R = 3`) recovers directly from surviving peer RAM without touching shared Lustre/object storage.

## Verified Metrics Table (`sim.py`, `16 GB/GPU` shard, `2.0 s/step`, `50K` GPU-hr MTTF)

| Scale (MTBF) | Strategy | Intv (steps) | Stall/Ckpt | Drain | `R` | Stall % | Rollback % | Restart % | Goodput % |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1,024 GPUs** | `Sync-ParallelFS` | 980 | 10.923 s | 0.000 s | 3 | 0.55 | 0.56 | 0.03 | 98.86 |
| (`2929.7 min`) | `Async-LocalNVMe` | 25 | 0.160 s | 6.138 s | 1 | 0.32 | 0.14 | 0.03 | 99.51 |
| | `Unbuffered-HostCopy` | 50 | 2.098 s | 0.000 s | 3 | 2.05 | 0.03 | 0.01 | 97.91 |
| | **`ZeroStall-RDMACkpt`** | **50** | **0.030 s** | **2.098 s** | **3** | **0.03** | **0.03** | **0.01** | **99.93** |
| **32,768 GPUs** | `Sync-ParallelFS` | 980 | 349.525 s | 0.000 s | 3 | 14.78 | 17.42 | 2.35 | 65.45 |
| (`91.5 min`) | `Async-LocalNVMe` | 25 | 0.160 s | 6.138 s | 1 | 0.31 | 4.46 | 1.93 | 93.30 |
| | `Unbuffered-HostCopy` | 50 | 2.098 s | 0.000 s | 3 | 2.05 | 0.91 | 0.33 | 96.72 |
| | **`ZeroStall-RDMACkpt`** | **10** | **0.030 s** | **2.098 s** | **3** | **0.15** | **0.18** | **0.33** | **99.34** |
| **100,000 GPUs** | `Sync-ParallelFS` | 980 | 1066.667 s | 0.000 s | 3 | 30.21 | 46.67 | 14.29 | **8.84** |
| (`30.0 min`) | `Async-LocalNVMe` | 25 | 0.160 s | 6.138 s | 1 | 0.28 | 12.27 | 11.63 | 75.81 |
| | `Unbuffered-HostCopy` | 43 | 2.098 s | 0.000 s | 3 | 2.36 | 2.37 | 0.99 | 94.29 |
| | **`ZeroStall-RDMACkpt`** | **10** | **0.030 s** | **2.098 s** | **3** | **0.15** | **0.55** | **0.99** | **98.31** |
| **100K (Fixed 10)** | `Sync-ParallelFS` | 10 | 1066.667 s | 0.000 s | 3 | 84.14 | 0.48 | 14.29 | **1.10** |
| (`30.0 min`) | `Unbuffered-HostCopy` | 10 | 2.098 s | 0.000 s | 3 | 9.40 | 0.55 | 0.99 | 89.06 |
| | **`ZeroStall-RDMACkpt`** | **10** | **0.030 s** | **2.098 s** | **3** | **0.15** | **0.55** | **0.99** | **98.31** |

## Lean 4 Theorem Inventory (`proofs.lean`)

10 public pure Lean 4 `Init` theorems (`0 sorry`, `0 import Mathlib`, `0 custom axioms`):
1. `stall_free_pcie_rdma_condition` — `(t_pcie + t_rdma) - I * t_step = 0 ↔ t_pcie + t_rdma ≤ I * t_step`
2. `cleared_denom_pcie_rdma_bw` — cross-multiplied PCIe+RDMA bandwidth sufficiency bound
3. `double_buffer_host_ram_fit` — `2 * S_shard + H_sys ≤ H_total ↔ 2 * S_shard ≤ H_total - H_sys`
4. `young_daly_am_gm_lower_bound` — exact AM-GM Young-Daly optimality lower bound `2 * I * opt ≤ 2 * M * C + I * I`
5. `goodput_gain_over_sync_storage` — strict wall-time & cross-multiplied goodput dominance
6. `peer_replication_durability` — `f < R → R - f ≥ 1` intact replicas across failure domains
7. `local_nvme_single_failure_data_loss` — `R = 1, f = 1 → 0` intact replicas
8. `pfs_volume_scales_linearly_with_gpus` — `N1 < N2 → N1 * S < N2 * S`
9. `unbuffered_copy_incurs_stall` — `t_drain > 0 → T_work < T_work + t_drain`
10. `joint_zerostall_durable_window` — joint zero-stall + double-buffer RAM + `R`-way durability iff-window

## Reproduction Commands

```bash
cd /working_dir/c_2864d5da31771b45/optimisation-overload/async-inmemory-rdma-checkpoint-zero-stall
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
