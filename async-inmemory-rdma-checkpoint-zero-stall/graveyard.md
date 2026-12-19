# Graveyard: Rejected Naive Checkpointing Designs (`async-inmemory-rdma-checkpoint-zero-stall`)

All 4 entries below are falsified with exact quantitative `breaks_at` thresholds on `1K–100K` GPU clusters (`16 GB/GPU` shard, `2.0 s/step`, `1.5 TB/s` shared PFS, `50 GB/s` PCIe Gen5 D2H, `18 GB/s` throttled RDMA, `50,000` GPU-hr MTTF → `30.0 min` MTBF at 100K GPUs).

## 1. Synchronous Parallel Filesystem Checkpointing (`Sync-ParallelFS`)
- **`kind`:** `hardware_wall`
- **`strategy`:** Pause all GPUs and flush `N * 16 GB` synchronously to shared Lustre/object storage (`1.5 TB/s` aggregate).
- **`breaks_at`:** Aggregate checkpoint volume grows linearly with `N` (`N * S`), crossing **`349.5 s`** per checkpoint at `32,768` GPUs (`65.45%` goodput) and **`1,066.67 s` (`17.8 min`)** at `100,000` GPUs — approaching the `30.0 min` cluster MTBF and collapsing effective goodput to **`8.84%`** (or **`1.10%`** if forced to checkpoint every 10 steps, `89.4×` worse than `ZeroStall-RDMACkpt`). Formalized in Lean 4 Theorems 5 and 8.
- **`salvage`:** Shared PFS remains useful strictly as an asynchronous background archival tier (every `250–500` steps) off the critical path.
- **`closeness`:** Viable only at small scale (`<= 1,024` GPUs, `10.92 s` stall, `98.86%` goodput) where total volume stays `< 20 TB`.

## 2. Asynchronous Local NVMe Checkpointing (`Async-LocalNVMe`, `R = 1`)
- **`kind`:** `gap`
- **`strategy`:** Stage checkpoints asynchronously to local node Gen5 NVMe SSDs (`2.75 GB/s/GPU`, `6.14 s` drain) to bypass the shared PFS bandwidth wall without RDMA peer replication.
- **`breaks_at`:** Durability `R = 1` tolerates **`0` node failures** (`1 - 1 = 0`, Lean 4 Theorem 7). At `100,000` GPUs (`30.0 min` MTBF), every node failure destroys its local NVMe shard and forces rollback to the infrequent `250`-step archival PFS snapshot, incurring **`12.27%` rollback waste + `11.63%` cold PFS restart overhead** and dropping goodput to **`75.81%`** (`-22.50 pp` vs `ZeroStall-RDMACkpt`).
- **`salvage`:** Local NVMe staging is useful as a secondary warm spillover when host DRAM is scarce, provided cross-rack peer replication (`R >= 2`) protects against single-node loss.
- **`closeness`:** Competitive only when cluster MTBF is multi-day (`<= 1,024` GPUs, `99.51%` goodput) or when failures are strictly software-only without node loss.

## 3. Unbuffered Single-Buffer Host Copy (`Unbuffered-HostCopy`)
- **`kind`:** `overhead_exceeds_gain`
- **`strategy`:** Use a single `16 GB/GPU` host staging buffer (halving pinned host RAM vs double-buffering) and block GPU training until D2H copy + RDMA peer replication (`2.098 s`) complete before resuming.
- **`breaks_at`:** Exposes the full `2.098 s` drain on every checkpoint (Lean 4 Theorem 9). Under frequent `10`-step checkpointing (`20 s` window) at `100,000` GPUs, burns **`9.40%` checkpoint stall overhead** and drops goodput to **`89.06%`** (`-9.25 pp` vs `ZeroStall-RDMACkpt`'s `98.31%`). Even at Young-Daly `43` steps, still loses `-4.02 pp` (`94.29%`).
- **`salvage`:** Cross-rack `R = 3` peer RDMA recovery (`18 s` restart) is retained; simply doubling the pinned staging buffer (`16 -> 32 GB/GPU`, well within `64 GB/GPU` host DRAM budget) eliminates the entire `2.098 s` stall.
- **`closeness`:** Acceptable only when host RAM is severely constrained (`< 32 GB/GPU`) and checkpoint intervals exceed `200` steps.

## 4. Sub-Drain-Window Over-Frequent Checkpointing (`I * T_step < T_pcie + T_rdma`)
- **`kind`:** `regime_inversion`
- **`strategy`:** Push checkpoint cadence below the PCIe D2H + background RDMA drain time (`2.098 s`) — e.g., every `1` step at `1.0 s/step` — expecting zero-stall behavior from double-buffering alone.
- **`breaks_at`:** Violates Lean 4 Theorem 1 (`t_pcie + t_rdma ≤ I * t_step`). When `I * T_step = 1.0 s < 2.098 s`, the active buffer is still draining when the next checkpoint triggers, exposing **`1.128 s`** of back-pressure stall per step (`> 50%` slowdown).
- **`salvage`:** Enforcing `I >= ceil((T_pcie + T_rdma) / T_step)` guarantees strictly zero steady-state pipeline stall.
- **`closeness`:** Requires `>= 2` steps at `2.0 s/step` (standard `10–50` step cadence has `9.5×–47.6×` drain headroom).
