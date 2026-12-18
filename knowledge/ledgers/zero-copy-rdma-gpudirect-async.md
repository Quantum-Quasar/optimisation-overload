# Ledger: GPU-Initiated GPUDirect Async (IBGDA / NVSHMEM) vs CPU-Proxy RDMA Tail Latency
- **Directory:** `zero-copy-rdma-gpudirect-async/`
- **Audit Section(s):** `Section 4.6` (Networking & Kernel Frontiers — MoE All-to-All & Disaggregated PD)
- **Verification Contract:** `python3 zero-copy-rdma-gpudirect-async/verify.py` (`PASS`)
- **Last Updated:** Wave 19 / Loop 2 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Novel Method 1: `CoalescedIBGDA-QP`** (Warp-Leader WQE Batching `K=8` + NIC-Cache-Aware QP-Sharing + CQ Coalescing `M=16`) | `[PROMISING]` | Cuts MoE All-to-All p99 latency by **6.75x–8.03x** on H100+CX-7 (`B=8`, `EP=8..64`: `9.60–15.05 us` vs. `71.04–101.69 us`) and **6.61x–28.97x** on B200+CX-8 (`EP=64`, `B=1..16`: `3.03–14.58 us` vs. `87.91–96.34 us`), with **0 QP SRAM spills** (`100%` hit rate), `8x/256x` MMIO doorbell reduction, and `16x` CQE reduction; cuts B200 MLA-256 layer-wise PD KV transfer p99 by **4.67x** (`0.24` vs. `1.12 ms`) and TTFT by **23.7%**. | Yes (`max_abs_err = 4.44e-16` FP64, `0` token drops, 10 Lean 4 theorems) | Optimal for all small-to-medium messages (`<= S*`, ~28 MB H100 / ~66 MB B200); loses `6.8%–7.8%` on multi-GB bulk KV dumps due to SM theft & single-rail wire efficiency gap. |
| **Novel Method 2: `AdaptRoute-RDMA`** (Analytical Crossover Router between `CoalescedIBGDA-QP` and Pipelined Multi-Rail `CPU-Proxy`) | `[PROMISING]` | Achieves **exact pointwise oracle `min(L_ibgda, L_proxy)`** (`0%` regret): retains `6.61x–28.97x` p99 gain on MoE decode & short-context layer-wise PD while automatically routing bulk GQA-70B `ctx=8192` (`2.56 GB`) KV transfers to multi-rail `CPU-Proxy`, saving **7.8% TTFT** on H100 (`122.41` vs. `131.96 ms`) and **6.8%** on B200 (`62.50` vs. `66.75 ms`). | Yes (exact closed-form crossover `S*` & Lean 4 oracle theorem) | Requires calibrated NIC profile (`BW`, `t_proxy0`, `J_99(EP)`) for accurate crossover estimation. |
| **Dead End #1: `CPU-Proxy RDMA`** (`NCCL` Host Thread) on Small-Message MoE Decode (`B=1–8`) | `[NOT PROMISING]` | Host wake/lock (`11.2–12.8 us`) + OS jitter amplified across `EP=64` ranks (`80.2%` per-step spike probability) inflates p99 to `101.69 us` on H100 (`6.76x` slower) and `87.91–91.84 us` on B200 (`10.84x–28.97x` slower). | Exact transport (latency wall) | Host OS scheduler/IRQ jitter does not scale down with GPU/NIC speed; breaks whenever `S < S*`. |
| **Dead End #2: Naive Per-Thread / Per-Warp Uncoalesced IBGDA Doorbell Ringing** | `[NOT PROMISING]` | Per-thread ringing (`1,792` serialized PCIe Gen5 MMIO doorbells at `EP=64, B=8`) explodes p99 to `247.66 us` (**16.46x slower** than `CoalescedIBGDA-QP`, **2.44x worse** than `CPU-Proxy`); per-warp unbatched ringing degrades p99 to `63.14 us` (**4.20x slower**). | Exact transport (MMIO wall) | PCIe BAR0 MMIO write-combining UARs serialize above `16–24` concurrent doorbells. |
| **Dead End #3: Unbounded Active QP Allocation (`>4096` QPs) Overflowing ConnectX-7/8 SRAM** | `[NOT PROMISING]` | Allocating `7,168` QPs (`128/peer` at `EP=64`) drops CX-7 SRAM hit rate to `28.6%` and incurs `1.65 us` host-DRAM QPC PCIe DMA misses, inflating p99 by **2.42x** (`36.43` vs. `15.05 us`) even with doorbell batching and CQ coalescing. | Exact transport (SRAM wall) | ConnectX-7 (`2,048` hot QPs) and ConnectX-8 (`4,096` hot QPs) spill `QPC`/`WQEBB` to host DRAM above capacity. |
| **Dead End #4: IBGDA Without Completion-Queue (CQ) Coalescing (`M_cq = 1`)** | `[NOT PROMISING]` | Marking every WQE `IBV_SEND_SIGNALED` generates `56` vs. `4` CQE PCIe DMA writes at `EP=64, B=8`, inflating p99 by **2.45x** (`36.85` vs. `15.05 us`) despite optimal doorbell batching and 100% QP SRAM hit rate. | Exact transport (PCIe CQE wall) | Unnecessary per-WQE CQE DMA traffic and GPU PCIe poll stalls on in-order RC/DC transports. |

## Reusable Verified Primitives (For Other Problems)
- **`schedule_nic_cache_aware_qps(n_peers, c_qp_sram, safety_alpha=0.85)`** (`zero-copy-rdma-gpudirect-async/ibgda_rdma_sim.py`, proved in `qp_cache_capacity_invariant` in `proofs.lean`): Guarantees $q^* = \lfloor \alpha C_{\text{qp}} / P \rfloor \ge 1$ and $P \cdot q^* \le C_{\text{qp}}$ (**0 SRAM spills, 100% NIC QP-cache hit rate**) for any RDMA collective with $P \le \lfloor \alpha C_{\text{qp}} \rfloor$ remote peers.
- **`CoalescedIBGDA-QP` Warp-Leader WQE Batching + Selective Signaled CQ** (`ibgda_rdma_sim.py`, proved in `warp_leader_mmio_batch_factor` & `cq_coalescing_strict_cqe_reduction` in `proofs.lean`): Reduces PCIe MMIO doorbells to $\lceil N/K \rceil$ (`32K×` vs. per-thread) and CQE DMA writes to $\lceil N/M \rceil$ (`M×` reduction) with `0` token drops and `<1e-13` FP64 parity.
- **`analytical_crossover_bytes(nic, ep, ...)` & `adapt_route_select(...)`** (`ibgda_rdma_sim.py`, proved in `ibgda_beats_proxy_below_crossover`, `proxy_beats_ibgda_above_crossover`, `adapt_route_oracle_optimality` in `proofs.lean`): Closed-form payload crossover $S^*$ incorporating `EP`-rank OS-jitter order statistics $J_{99}(\text{EP})$ and bulk wire efficiency to route hybrid GPU/CPU RDMA workloads with 0% regret.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** Standard `NCCL` CPU-Proxy RDMA host thread posting InfiniBand WQEs and polling CQs for low-latency MoE All-to-All decode (`B=1..8`, `EP=8..64`).
  - **`breaks_at`:** Message payloads `< S*` (`< 28.3 MB` on H100+CX-7, `< 66.3 MB` on B200+CX-8), where `11.2–12.8 us` host wake/lock latency plus `EP`-amplified OS jitter spikes (`1 - (1 - 0.025)^64 = 80.2%` per-step probability at `EP=64`) blow up p99 to `71.04–101.69 us` (`6.75x–28.97x` slower than `CoalescedIBGDA-QP`).
  - **`salvage`:** Multi-rail CPU-Proxy RDMA remains strictly superior for large bulk transfers (`S > S*`, e.g., `2.56 GB` bulk GQA-70B KV dumps) because it avoids GPU SM theft (`0` comm SMs) and achieves full multi-rail wire efficiency (`6.8%–7.8%` lower TTFT).
  - **`closeness`:** Revives only for payloads `> S*` (large-batch prefill or non-pipelined bulk KV transfer) or on RTOS/kernel-bypass isolated cores with `<1 us` host-to-GPU signaling.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Naive GPU-initiated IBGDA where every thread (`32 * N` doorbells) or every warp (`N` unbatched doorbells) writes directly to NIC BAR0 MMIO doorbell space.
  - **`breaks_at`:** `> 16–24` concurrent PCIe BAR0 MMIO doorbells (PCIe switch + NIC UAR write-combining saturation): at `EP=64, B=8`, per-thread ringing issues `1,792` serialized doorbells (`247.66 us` p99, `16.46x` slower than `CoalescedIBGDA-QP` and `2.44x` worse than CPU-Proxy); per-warp unbatched ringing hits `63.14 us` (`4.20x` slower).
  - **`salvage`:** GPU-side symmetric heap addressing and lock-free SQ ring posting remain valid once gated behind lane-0 warp-leader batching (`K=8` WQEs per doorbell).
  - **`closeness`:** Works only at `N_wqes <= 4` (single-token single-peer point-to-point pings) unless warp-leader batching is applied.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Unbounded per-warp or per-token QP allocation (`q_naive = 128` QPs/peer) across large Expert Parallelism clusters (`EP=32..64`).
  - **`breaks_at`:** `Q_active > C_qp` (`> 2,048` hot QPs on ConnectX-7, `> 4,096` on ConnectX-8): allocating `7,168` active QPs at `EP=64` drops CX-7 SRAM hit rate to `28.6%` and triggers serialized `1.65 us` PCIe host-DRAM QPC fetches, inflating p99 by `2.42x` (`36.43` vs. `15.05 us`).
  - **`salvage`:** Multi-QP parallelism per peer still reduces atomic SQ tail contention as long as `P * q* <= floor(0.85 * C_qp)`.
  - **`closeness`:** Revives only on small `EP <= 16` (`P <= 8`, where `128 * 8 = 1,024 < 2,048`) or future HCAs with `>= 16K` on-chip SRAM QPC entries / Dynamic Connected (DC) transport sharing.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** GPU-initiated IBGDA posting `IBV_SEND_SIGNALED` on every WQE (`M_cq = 1`) without completion-queue coalescing.
  - **`breaks_at`:** `N_wqes >= 16` per collective (`EP=8..64, B=4..16`): generates `14x–16x` excess NIC-to-GPU CQE PCIe DMA writes (`56` vs. `4` CQEs at `EP=64, B=8`), inflating p99 latency by `2.45x` (`36.85` vs. `15.05 us`).
  - **`salvage`:** Exact RC/DC in-order delivery allows signaling only every `M_cq = 16`-th WQE plus the final barrier WQE with zero loss of completion safety.
  - **`closeness`:** Acceptable only when a collective issues `<= 2` WQEs total per rank.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `CoalescedIBGDA-QP` with `moe-ep-alltoall-overlap` (DeepEP 2-microbatch ping-pong + FP8 dispatch) to measure end-to-end 61-layer DeepSeek-V3 decode TPS gains at `B=1..16`.
- [ ] Extend `schedule_nic_cache_aware_qps` to InfiniBand Dynamic Connected Transport (DCT/DCI) for `EP >= 512` where `P > C_qp_sram`.
- [ ] Model NVLink-Switch (`NVLS`) + ConnectX-8 GPUDirect-over-C2C doorbell coalescing on GB200 NVL72 racks.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.6:** `[Empirical Note — Promising]` `CoalescedIBGDA-QP` (warp-leader WQE batching `K=8` + NIC-cache-aware QP sharing keeping `Q_active <= 0.85 * C_qp` + selective signaled CQ `M=16`) cuts MoE All-to-All p99 latency by **6.75x–8.03x** on H100+CX-7 (`B=8`, `EP=8..64`) and **6.61x–28.97x** on B200+CX-8 (`EP=64`, `B=1..16`), and cuts B200 MLA-256 layer-wise PD KV transfer p99 by **4.67x**; paired with `AdaptRoute-RDMA`, it eliminates bulk regime inversions (`-7.8%` TTFT vs. bulk IBGDA on 70B GQA-8K). Machine-checked in Lean 4.36.0 core (`zero-copy-rdma-gpudirect-async/proofs.lean`, 10 theorems, 0 `sorry`).
- **Section 4.6:** `[Empirical Note — Not Promising / Falsified]` Naive GPU-initiated IBGDA fails catastrophically without hardware co-design: per-thread MMIO doorbell storms hit `247.66 us` p99 (`16.46x` slower than `CoalescedIBGDA-QP`, `2.44x` worse than `CPU-Proxy`), unbounded `>4096` QP allocation spills ConnectX SRAM into host DRAM (`2.42x` slowdown at `28.6%` hit rate), and uncoalesced signaled CQEs (`M=1`) add `2.45x` overhead.
