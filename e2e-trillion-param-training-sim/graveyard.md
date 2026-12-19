# Graveyard: Rejected & Failed 1T-Parameter Cluster Training Designs

Every rejected design below was evaluated in `sim.py` on the same 1.02T-parameter MoE+Dense model (`128` layers, `256` experts, `top_k = 8`, `68B` active params) across `16,384` to `98,304` Blackwell-class GPUs (`192 GB HBM3e`, `$3.50/GPU-hr`).

---

## 1. `[NOT PROMISING]` Excessive Tensor Parallelism Spilling Across RDMA (`TP32-RDMA-Spill`)
- **Design**: `TP = 32, PP = 8, EP = 8` in FP8 with async RDMA checkpointing.
- **Failure Mode (`breaks_at`)**: Once `TP > 16`, synchronous critical-path TP AllGather/ReduceScatter spills out of `1,800 GB/s` NVLink onto `100 GB/s` inter-node RDMA. Exposed communication explodes to `>81%` of total step time, collapsing FP8 MFU into single digits.
- **Verified Quantitative Evidence (`98,304` GPUs)**:
  - `Comm = 81.5%`, `EffMFU = 7.7%`, `Goodput = 83.34M tok/s`, **`$/1Mtok = $1.147`** (`10.4x` more expensive than `Trillion5D-NVFP4` **`$0.110`**!).

---

## 2. `[NOT PROMISING]` Deep Pipeline Parallelism Without Interleaving (`PP64-BubbleCliff`)
- **Design**: `TP = 4, PP = 64, EP = 16` in FP8 using standard 1F1B (`interleaved_v = 1`).
- **Failure Mode (`breaks_at`)**: Formally proved in `proofs.lean` (Theorems 2–3): with `PP = 64`, the 1F1B bubble fraction `(P - 1) / ((P - 1) + M)` hits **`49.6%`**, idling nearly half the 98K-GPU cluster every step.
- **Verified Quantitative Evidence (`98,304` GPUs)**:
  - `Bub = 49.6%`, `EffMFU = 29.2%`, `Goodput = 316.29M tok/s`, **`$/1Mtok = $0.302`** (`2.75x` more expensive than `Trillion5D-NVFP4`).

---

## 3. `[NOT PROMISING]` Synchronous Checkpointing + Unmitigated Stragglers (`FP8-Sync-Unmitig`)
- **Design**: Fast FP8 compute (`TP = 8, PP = 8, EP = 8`, Interleaved 1F1B `v = 4`), but using synchronous parallel-FS checkpointing (`95s` stall) and unmitigated synchronous barrier stragglers (`sigma = 0.055`).
- **Failure Mode (`breaks_at`)**: Formally proved in `proofs.lean` (Theorems 5 & 7): at `98,304` GPUs, cluster MTBF drops to `~1.8 hrs`, causing sync checkpoint stalls + rollbacks to cut availability from `97.1%` down to **`83.0%`**, while log-normal extreme-value straggler tail (`F^{-1}(1 - 1/N)`) slows every barrier step.
- **Verified Quantitative Evidence (`98,304` GPUs)**:
  - `Avail = 83.0%`, `EffMFU = 38.0%`, `Goodput = 412.15M tok/s`, **`$/1Mtok = $0.232`** vs `Trillion5D-FP8` **`50.7% MFU / 549.92M tok/s / $0.174`** (`-25.1%` lost cluster throughput at the same FP8 precision!).

---

## 4. `[NOT PROMISING]` Classical BF16 + Sync Checkpointing + Standard 1F1B (`BF16-Sync-1F1B`)
- **Design**: `TP = 8, PP = 8, EP = 8` in BF16 (`2,250 TFLOPS` peak), standard 1F1B, synchronous checkpointing, unmitigated stragglers.
- **Failure Mode (`breaks_at`)**: Compounding `4x` lower compute roofline than NVFP4, `30.4%` pipeline bubble, `83.0%` availability at 98K GPUs, and `3.56x` heavier activation/weight communication bytes.
- **Verified Quantitative Evidence (`98,304` GPUs)**:
  - `EffMFU = 31.5%`, `EffTFLOPS = 709`, `Goodput = 170.76M tok/s`, **`$/1Mtok = $0.560`** (`5.09x` more expensive than `Trillion5D-NVFP4`).
