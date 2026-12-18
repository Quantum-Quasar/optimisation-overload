# Ledger: Blackwell SM100 TMEM Persistent Megakernels Beyond Hopper's 168-Reg Cliff
- **Directory:** `blackwell-tmem-megakernel/`
- **Audit Section(s):** `Section 5.2 / Wave 15 Frontier #2`
- **Verification Contract:** `python3 blackwell-tmem-megakernel/verify.py` (`PASS`)
- **Last Updated:** Wave 15 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`TMEM-MegaFuse` (256 KB TMEM Double-Buffered 4-Role `setmaxnreg` + `AdaGrid` 1-Way Megakernel)** | `[PROMISING]` | B200 `B=1, L=32K`: **136.93 µs** (`0` spills, `256` TMEM cols = `2` CTAs/SM, `1` launch) — **`2.711×`** vs H100 4-way (`371.20 µs`), **`1.130×`** vs B200 2-way (`154.67 µs`), **`12.851×`** vs H100 mono spill (`1759.69 µs`); scales **`2.709×–3.013×`** across `B=1..32, L=32K..128K` | Exact FP64 parity (`7.11e-15` KIVI+Quest, `1.00` NIAH; `1.35e-16` TVD XGrammar, `0` illegal) + 8 Lean 4 theorems | Holds whenever per-CTA TMEM `<= 256` cols (`2` CTAs/SM) and `w_slice <= 32` cols |
| **`SpillFree-PartitionDP` (Exact $O(N^2)$ RF/SMEM/TMEM Operator-DAG Partitioner)** | `[PROMISING]` | **`0.0 µs` gap** vs all `2,048` brute-force partitions: selects `7`-way `<=156`-reg on H100 (`192.53 µs`), **1-way `TMEM-MegaFuse`** on B200 (`71.87 µs`, `<=128` regs, `256` TMEM cols, **`2.679×`** vs H100 DP), and auto-splits to `3`-way on adversarial `320`-col TMEM | Exact global optimum (Lean 4 `spillfree_dp_bellman_optimality` + exhaustive $2^{11}$ oracle) | $O(N^2)$ DP over contiguous operator chains; guarantees `0` spills on both SM90 & SM100 |
| **Dead End D1: Monolithic MPK Ported Without `tcgen05` TMEM Offload** | `[NOT PROMISING]` | `288` req > `152` alloc & `255` cap (`136` spilled regs/thread) -> **`4.741×`** collapse on H100 (`1759.69` vs `371.20 µs`) and **`5.397×`** collapse on B200 (`739.04` vs `136.93 µs`) | Exact sim + Lean 4 theorem | Guardrail C1 register cliff (`168` WG cliff, `255` hardware cap) |
| **Dead End D2: Over-Allocating TMEM Columns (`>256` Occ-Halving / `>512` Overflow)** | `[NOT PROMISING]` | `384` cols/CTA halves occupancy (`2 -> 1` CTA/SM, **`2.389×`** slower: `327.17 µs`); `768` cols/CTA (`>512`) fails allocation and spills `120` regs (**`10.034×`** slower: `1373.99 µs`) | Exact sim + Lean 4 theorem | SM100 TMEM hard ceiling `128 lanes × 512 cols = 256 KB` |
| **Dead End D3: Unpartitioned Epilogue RF Contention with XGrammar Bitsets** | `[NOT PROMISING]` | Colliding XGrammar bitsets + full `128`-col TMEM drain inside consumer WG spikes demand to `272` regs (`120` spills) -> **`3.876×`** slower (`530.72` vs `136.93 µs`) | Exact sim + Lean 4 theorem | Requires 4-role `setmaxnreg` `(40, 144, 144)` + narrow `w_slice <= 32` `tcgen05.ld` |
| **Dead End D4: Tiny-Grid Static Persistent Launch (`T_tiles < 148` SMs)** | `[NOT PROMISING]` | At `B=1, H_kv=8` (`8` tiles < `148` B200 SMs), **`94.59%`** of SMs sit idle (`5.41%` util) -> **`10.224×`** slower (`1400.03` vs `136.93 µs`) | Exact sim | Tail-wave quantization without `AdaGrid` Split-KV/Split-V dispatch |

## Reusable Verified Primitives (For Other Problems)
- **`allocate_tmem_double_buffer` (`blackwell-tmem-megakernel/tmem_megafuse.py`, Lean 4: `tmem_capacity_exact_256kb`, `tmem_double_buffer_occupancy_bound`)**: Exact SM100 `128 × 512 × 4 B = 256 KB` TMEM bank allocator enforcing `2 * c_acc + c_epi <= 512` and `occ * c_cta <= 512` (optimal `256` cols/CTA = `2` CTAs/SM).
- **`allocate_4role_setmaxnreg` (`blackwell-tmem-megakernel/tmem_megafuse.py`, Lean 4: `blackwell_4role_setmaxnreg_conservation`, `tmem_slice_epilogue_zero_contention`)**: Exact 8-reg aligned `(40, 144, 144)` 512-thread allocation (`60,416 <= 65,536`, `5,120` headroom, `0` spills) isolating TMA/UMMA-issue, Ping-Pong KIVI+Quest consumers, and narrow-slice (`w_slice <= 32`) `Top-p + XGrammar` epilogue.
- **`spillfree_partition_dp` (`blackwell-tmem-megakernel/partition_dp.py`, Lean 4: `spillfree_dp_bellman_optimality`)**: Exact $O(N^2)$ RF/SMEM/TMEM-constrained operator-DAG partitioner certified against exhaustive $2^{N-1}$ enumeration (`0.0 µs` gap), reusable for any multi-stage inference or training megakernel compiler.
- **`tmem_sliced_topp_xgrammar` (`blackwell-tmem-megakernel/tmem_megafuse.py`)**: Exact `TVD = 0.0` (`1.35e-16`), `0`-illegal-token grammar-masked nucleus epilogue streaming `32`-col TMEM slices with `SUBTILE=128` skipping and 16-bin online log-histogram bracketing.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Porting a monolithic Attention (`KIVI+Quest`) + GEMV + `Top-p/XGrammar` persistent megakernel without `tcgen05` TMEM accumulator offload (Dead End D1).
  - **`breaks_at`:** Live RF demand hits `288` regs/thread (`128` FP32 accumulators + `112` KIVI/Quest/Softmax + `48` epilogue), exceeding Hopper's `168`-reg warp-group cliff and the `255`-reg architectural cap (`136` spilled regs/thread), collapsing performance **`4.741×`** on H100 (`1759.69` vs `371.20 µs`) and **`5.397×`** on B200 (`739.04` vs `136.93 µs`).
  - **`salvage`:** The fused persistent control-flow graph and `KIVI+Quest` + `SUBTILE=128` algorithms remain exact once accumulators offload to TMEM.
  - **`closeness`:** Revived immediately on Blackwell SM100 by enabling `tcgen05` TMEM double-buffering (`TMEM-MegaFuse`, `0` spills); on Hopper SM90, use `SpillFree-PartitionDP` to keep `<=160` regs/thread across isolated sub-megakernels.

- **`kind`:** `hardware_wall`
  - **`strategy`:** Over-allocating Blackwell TMEM columns per CTA via wide `192`-col double buffers (`384` cols/CTA) or triple-buffered `256`-col banks (`768` cols/CTA) (Dead End D2).
  - **`breaks_at`:** Above `256` cols/CTA (`384` cols), `occ * c_cta <= 512` forces `occ <= 1` CTA/SM (`2 -> 1` occupancy halving, **`2.389×`** slower: `327.17` vs `136.93 µs`); above `512` cols/CTA (`768` cols), SM100 allocation fails outright and falls back to `120`-reg RF spills (**`10.034×`** slower: `1373.99 µs`).
  - **`salvage`:** Double-buffering with `128` cols/bank (`256` cols/CTA = `128 KB`) sustains `occ = 2` CTAs/SM at exact `100%` (`512` cols) TMEM utilization.
  - **`closeness`:** Only revivable if a future post-Blackwell SM expands TMEM beyond `512` columns per SM, or when `SpillFree-PartitionDP` splits wide-tile ops into 2–3 spill-free sub-kernels.

- **`kind`:** `hardware_wall`
  - **`strategy`:** Running `Top-p + XGrammar` bitmask decoding and full `128`-col TMEM tile drain inside the consumer warp group without 4-role `setmaxnreg` separation (Dead End D3).
  - **`breaks_at`:** Merging `112` KIVI/Quest consumer regs + `96` XGrammar/histogram regs + `64` full-tile drain regs spikes demand to `272` regs/thread (`120` spilled regs past `144`), degrading B200 latency **`3.876×`** (`530.72` vs `136.93 µs`) despite TMEM being active.
  - **`salvage`:** XGrammar `SUBTILE=128` + 16-bin online log-histogram stays `TVD = 0.0` once isolated in Role 3 (`144` regs) with narrow `w_slice <= 32`-col `tcgen05.ld` drains (`96 + 32 = 128 <= 144` regs, `0` spills).
  - **`closeness`:** Works unpartitioned only for trivial greedy (`argmax`) epilogues with no grammar bitmask or histogram state (`<= 32` epilogue regs).

- **`kind`:** `regime_inversion`
  - **`strategy`:** Launching a static 1-tile-per-CTA persistent megakernel on low-batch decode grids (`B * H_kv < 148` SMs on B200) (Dead End D4).
  - **`breaks_at`:** At `B=1, H_kv=8`, only `8` output tiles exist (`5.41%` SM util, **`94.59%`** of B200's `148` SMs idle), causing a **`10.224×`** slowdown (`1400.03` vs `136.93 µs`).
  - **`salvage`:** The entire `TMEM-MegaFuse` inner pipeline remains optimal once wrapped in `AdaGrid` Split-KV/Split-V dispatch (`split_factor = 16` -> `128/148 = 86.49%` SM util).
  - **`closeness`:** Static persistent dispatch works only at large batch sizes (`B >= 19` for `H_kv = 8`, where `B * H_kv >= 148`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `TMEM-MegaFuse` to **2-CTA Cluster UMMA (`tcgen05.mma.cta_group::2`)** with DSMEM multicast across paired SMs for `512 KB` aggregate TMEM on ultra-wide MoE experts.
- [ ] Compose `TMEM-MegaFuse` with **NVFP4 (`E4M3`, `B=16`)** weight dequantization inside the TMA/UMMA consumer loop to measure B200 FP4 decode ceilings.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 5.2 / Frontier #2:** `[Empirical Note — Promising]` **`TMEM-MegaFuse`** (`256 KB` SM100 TMEM double-buffering + 4-role `setmaxnreg` `(40, 144, 144)` + narrow `32`-col `tcgen05.ld` + `AdaGrid`) + **`SpillFree-PartitionDP`** (`0.0 µs` gap vs `2,048` brute-force partitions) solves Guardrail C1 on Blackwell B200, fusing `KIVI-2b/3b+Quest` + GEMV/FFN + `Top-p+XGrammar` into a **1-way zero-spill persistent megakernel** (`136.93 µs` at `B=1, L=32K`: **`2.711×`** vs H100 4-way, **`1.130×`** vs B200 2-way, **`12.851×`** vs H100 mono spill; `7.11e-15` FP64 attn parity, `TVD=0.0`, `8` Lean 4.36.0 core theorems in `blackwell-tmem-megakernel/proofs.lean`).
- **Section 5.2 / Frontier #2:** `[Empirical Note — Not Promising / Falsified]` Four Blackwell megakernel dead ends falsified: (D1) monolithic MPK without TMEM offload collapses `4.74×` (H100) / `5.40×` (B200); (D2) TMEM over-allocation halves occupancy past `256` cols (`2.39×` slower) and fails/spills past `512` cols (`10.03×` slower); (D3) unpartitioned XGrammar + full-tile TMEM drain spikes RF to `272` regs (`3.88×` slower); (D4) static persistent launch on `B=1` idles `94.59%` of B200 SMs (`10.22×` slower without `AdaGrid`) (`knowledge/ledgers/blackwell-tmem-megakernel.md`).
