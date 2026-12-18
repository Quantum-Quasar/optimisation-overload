# Zero-Copy GPU-Initiated RDMA (GPUDirect Async / IBGDA) vs. CPU-Proxy RDMA

**Lab:** `zero-copy-rdma-gpudirect-async/`  
**Audit Section:** Sec 4.6 (Networking & Kernel Frontiers — MoE All-to-All & Disaggregated PD)  
**Verification Contract:** `python3 zero-copy-rdma-gpudirect-async/verify.py` (`PASS`, 9/9 checks)  
**Formal Proofs:** `/usr/bin/lean zero-copy-rdma-gpudirect-async/proofs.lean` (`PASS`, 10 theorems, pure Lean 4.36.0 core `Init` only, 0 `sorry`, 0 custom axioms)

---

## 1. Problem Statement

In low-latency Mixture-of-Experts (MoE) decode ($B = 1\text{--}16$, $\text{EP} = 8\text{--}64$) and layer-wise disaggregated Prefill-Decode (PD) KV-cache transfers, standard **CPU-Proxy RDMA** (`NCCL` host proxy thread posting InfiniBand WQEs and ringing NIC doorbells over PCIe) injects $11\text{--}13\;\mu\text{s}$ of base host wake/lock latency plus heavy-tailed Linux OS scheduling/IRQ jitter. Because synchronous All-to-All collectives wait for the slowest of $\text{EP}$ ranks, even a $2.5\%$ per-rank OS jitter spike probability amplifies to $1 - (1 - 0.025)^{64} = 80.2\%$ per step at $\text{EP}=64$, blowing up p99 collective latency to $88\text{--}102\;\mu\text{s}$.

**GPUDirect Async (`IBGDA` / `NVSHMEM`)** lets GPU warps write WQEs and ring ConnectX-7/8 InfiniBand BAR0 doorbells directly over PCIe/NVLink, eliminating host OS jitter. However, **naive IBGDA collapses** under three hardware walls:
1. **PCIe MMIO Doorbell Serialization Storms** (per-thread/per-warp unbatched BAR0 writes).
2. **ConnectX-7/8 NIC On-Chip SRAM QP-Cache Thrashing** ($>2{,}048\text{--}4{,}096$ active QPs spilling `QPC`/`WQEBB` contexts into host DRAM over PCIe).
3. **Uncoalesced Completion-Queue (CQ) DMA Flooding** (signaling every micro-WQE).

---

## 2. Novel Algorithms Implemented

1. **`CoalescedIBGDA-QP` (`ibgda_rdma_sim.py`):**
   - **Warp-Leader WQE Batching ($K=8$):** Lane 0 aggregates $K=8$ token-expert WQEs into the Send Queue ring and rings a single 64-bit BlueFlame MMIO doorbell (`8x` fewer doorbells vs. per-warp, `256x` fewer vs. per-thread).
   - **NIC-Cache-Aware QP-Sharing Scheduler:** Caps QPs per remote peer to $q^* = \max(1, \lfloor \alpha C_{\text{qp}} / P \rfloor)$ ($\alpha = 0.85$), strictly guaranteeing $Q_{\text{active}} = P \cdot q^* \le \lfloor \alpha C_{\text{qp}} \rfloor < C_{\text{qp}}$ (**0 SRAM spills, 100% NIC QP-cache hit rate**) across $\text{EP}=8\text{--}256$.
   - **Selective Signaled-WQE CQ Coalescing ($M_{\text{cq}}=16$):** Signals only every 16th WQE (plus final barrier), cutting NIC-to-GPU CQE PCIe DMA writes and GPU poll stalls by `16x` while preserving exact InfiniBand RC/DC ordering.
2. **`AdaptRoute-RDMA` (`ibgda_rdma_sim.py`):**
   - Closed-form crossover router computing the exact payload threshold $S^*$ between `CoalescedIBGDA-QP` and pipelined multi-rail `CPU-Proxy RDMA` (accounting for $\text{EP}$-amplified OS tail jitter, bulk wire efficiency, and GPU SM theft).
   - Routes small-message MoE decode and short-context layer-wise PD ($S \le S^*$) to `CoalescedIBGDA-QP` and large bulk KV dumps ($S > S^*$) to multi-rail `CPU-Proxy RDMA`, achieving **exact pointwise oracle optimality** (0% regret).

---

## 3. Headline Quantitative Results (`seed=42`)

### A. MoE Decode All-to-All (`H100-SXM5 + ConnectX-7 400G NDR`, `B=8`, FP8 Dispatch `7.39 KB/tok`)

| Pathway | EP=8 p99 | EP=16 p99 | EP=32 p99 | EP=64 p99 | EP=64 DBs | EP=64 QPs (SRAM Hit) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CoalescedIBGDA-QP` (Novel 1)** | **9.60 us** | **9.60 us** | **13.09 us** | **15.05 us** | **7** | **1,736 (100.0%)** |
| **`AdaptRoute-RDMA` (Novel 2)** | **9.60 us** | **9.60 us** | **13.09 us** | **15.05 us** | **7** | **1,736 (100.0%)** |
| `CPU-Proxy RDMA` (Dead End #1) | 71.04 us (7.40x) | 77.12 us (8.03x) | 88.30 us (6.75x) | 101.69 us (6.76x) | 56 | 112 (100.0%) |
| `Naive IBGDA Per-Thread` (Dead End #2) | 131.04 us (13.65x) | 131.05 us (13.65x) | 212.11 us (16.20x) | 247.66 us (16.46x) | 1,792 | 5,152 (39.8%) |
| `Naive IBGDA Per-Warp` (Dead End #2) | 24.65 us (2.57x) | 24.66 us (2.57x) | 47.56 us (3.63x) | 63.14 us (4.20x) | 56 | 7,168 (28.6%) |
| `IBGDA QP-Overflow >4096` (Dead End #3) | 21.05 us (2.19x) | 21.08 us (2.20x) | 29.49 us (2.25x) | 36.43 us (2.42x) | 7 | 7,168 (28.6%) |
| `IBGDA No-CQ-Coalesce` (Dead End #4) | 22.16 us (2.31x) | 22.16 us (2.31x) | 31.95 us (2.44x) | 36.85 us (2.45x) | 7 | 1,736 (100.0%) |

### B. `B200-SXM6 + ConnectX-8 800G XDR` MoE Decode (`EP=64`, `B=1..128`)

| Batch `B` | Payload | `CPU-Proxy` p99 | `CoalescedIBGDA-QP` p99 | Speedup |
| :---: | :---: | :---: | :---: | :---: |
| `B=1` | 50.5 KB | 87.91 us | **3.03 us** | **28.97x** |
| `B=4` | 202.1 KB | 89.59 us | **5.30 us** | **16.90x** |
| `B=8` | 404.2 KB | 91.84 us | **8.48 us** | **10.84x** |
| `B=16` | 808.5 KB | 96.34 us | **14.58 us** | **6.61x** |
| `B=128` | 6.47 MB | 159.34 us | **104.19 us** | **1.53x** |

### C. Disaggregated PD KV Transfer & Crossover (`AdaptRoute-RDMA`)

- **Short-Context Layer-Wise MLA (`DeepSeek-V3-MLA-FP8`, `ctx=256`, B200+CX-8):** `CoalescedIBGDA-QP` cuts layer-wise KV transfer p99 by **4.67x** (`0.24 ms` vs. `1.12 ms` CPU-Proxy) and end-to-end TTFT p99 by **23.7%** (`0.87 ms` vs. `1.14 ms`).
- **Large-Context Bulk GQA (`Llama-3.1-70B-GQA-BF16`, `ctx=8192`, `2.56 GB` KV):** Multi-rail `CPU-Proxy` beats bulk `IBGDA` by **7.8%** on H100 (`122.41 ms` vs. `131.96 ms`) and **6.8%** on B200 (`62.50 ms` vs. `66.75 ms`). `AdaptRoute-RDMA` automatically flips to `cpu_proxy_rdma`, matching the oracle with **0% regret**.

---

## 4. Exact Reproduction Commands

```bash
# 1. Machine-check all 10 Lean 4.36.0 core theorems (0 sorry, 0 custom axioms)
/usr/bin/lean zero-copy-rdma-gpudirect-async/proofs.lean

# 2. Run the 9-check deterministic verification contract
python3 zero-copy-rdma-gpudirect-async/verify.py

# 3. Run the unit & parity test suite
pytest -q zero-copy-rdma-gpudirect-async/

# 4. Print full benchmark tables
python3 zero-copy-rdma-gpudirect-async/ibgda_rdma_sim.py
```
