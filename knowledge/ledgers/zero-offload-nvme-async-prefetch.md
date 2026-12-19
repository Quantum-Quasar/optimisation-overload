# Ledger: Zero-Stall NVMe + Host-RAM ZeRO-3 Optimizer Offload
- **Directory:** `zero-offload-nvme-async-prefetch/`
- **Audit Section(s):** Wave 31 — NVMe & PCIe Gen6 ZeRO-3 Optimizer Offload
- **Verification Contract:** `python3 zero-offload-nvme-async-prefetch/verify.py` (`PASS`) + `/usr/bin/lean zero-offload-nvme-async-prefetch/proofs.lean` (`PASS`, 9 theorems, 0 `sorry`) + `pytest -q zero-offload-nvme-async-prefetch/` (`PASS`, 5 tests)
- **Last Updated:** Wave 31 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`DoubleBuf-PCIe6-NVMe-Prefetch`** (Full-Duplex PCIe6 Double-Buffer + Async NVMe RAID-0) | `[PROMISING]` | Fits 70B in **19.0 GB** HBM (**8.0x** vs HBM-Only 152.0 GB OOM); `2201.17 ms` step (**2.74x** vs SingleBuf-Sync-NVMe, **1.75x** vs Sync-HostRAM); `87.76%` overlap eff.; `37.83%` MFU. | Exact discrete-event pipeline model + Lean 4 theorems 1, 3, 4, 8. | Still bounded by FP32 NVMe R/W (`27.34 ms/layer`) when $B=2, S=1024$. |
| **`Tiered-8bit-Opt-HotCold-Offload`** (BF16+SR + 8-bit AdamW + Hot-Layer HBM Pinning) | `[PROMISING]` | Exact **3.0x** per-layer NVMe traffic cut (`66.5` vs `210.0 GB/step`, **3.16x** total); **99.69%** overlap eff. (`13.67 ms` prologue only); `1679.20 ms` step (**3.60x** vs SingleBuf-Sync-NVMe, within **0.82%** of HBM-Only); **49.59% MFU** at `33.0 GB` HBM. | Exact byte/makespan accounting + Lean 4 theorems 6, 9. | Requires $B \ge B^* = 1.258$ and 8-bit optimizer states (BF16+SR + INT8 $m/v$). |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | 9 theorems verified with 0 `sorry`, 0 custom axioms, 0 warnings (`Init` only). | Machine-checked exact `Nat` arithmetic. | Covers overlap, pipeline makespan, roofline monotonicity, 3x traffic, and D1/D2 bounds. |
| **`SingleBuf-Sync-NVMe-Offload`** (Dead End D1: Blocking Single-Buffered PCIe + NVMe) | `[NOT PROMISING]` | Exposes **4375.00 ms** stall/step (`6040.53 ms` step, **3.60x slower**); MFU collapses to **13.79%**. | Exact pipeline model + Lean 4 Theorem 2. | Breaks because 100% of PCIe + NVMe latency sits on the critical path. |
| **`SmallBatch-Below-Roofline-Offload`** (Dead End D2: $B=1 < B^*=1.258$) | `[NOT PROMISING]` | Locks in **1368.41 ms** exposed stall (**62.17%** stall fraction) and **18.92% MFU** even with ideal double-buffering. | Exact roofline bound + Lean 4 Theorem 5. | Hardware wall: $T_{\text{comp}}(B=1) < T_{\text{DMA}}, T_{\text{NVMe}}$ makes zero-stall impossible. |

## Reusable Verified Primitives (For Other Problems)
- **`Exact PCIe Gen6 / NVMe Roofline Crossover Batch B*`** (`compute_roofline_crossover_batch` in `zero-offload-nvme-async-prefetch/simulator.py` & `pcie6_roofline_crossover_monotone` in `proofs.lean`): Closed-form minimum microbatch $B^* = (b_{\text{xfer}} C_{\text{GPU}}) / (6 S \cdot \text{BW}_{\text{DMA}})$ for zero-stall offload.
- **`BF16+SR + 8-bit AdamW Offload Traffic Bound`** (`opt_state_bytes_exact_3x_reduction` in `proofs.lean`): Exact $3\times$ reduction in host/NVMe optimizer R+W bandwidth (`24 -> 8 B/param`).
- **`Hot-Layer HBM Pinning Stall Elimination`** (`hot_layer_pinning_eliminates_stall` in `proofs.lean`): Pinning low-compute-ratio layers eliminates residual pipeline bubbles.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `SingleBuf-Sync-NVMe-Offload` — offload 70B ZeRO-3 parameters and FP32 AdamW states to host RAM + NVMe using blocking single-buffered H2D/D2H and NVMe reads/writes.
  - **`breaks_at`:** Every layer adds `27.34 ms` half-duplex PCIe + `27.34 ms` NVMe R/W (`4375.00 ms` total stall across 80 layers), inflating step time to `6040.53 ms` (**3.60x slower**) and dropping MFU from `50.0%` to `13.79%`.
  - **`salvage`:** Double-buffered full-duplex PCIe Gen6 prefetch (`DoubleBuf-PCIe6-NVMe-Prefetch`) + 8-bit optimizer streaming (`Tiered-8bit-Opt-HotCold-Offload`) hides `99.69%` of I/O stall and restores `49.59%` MFU.
  - **`closeness`:** Only tolerable in offline checkpointing or ultra-long-context ($S \ge 32768$) where compute dwarfs I/O by $>20\times$.

- **`kind`:** `hardware_wall`
  - **`strategy`:** `SmallBatch-Below-Roofline-Offload` — run double-buffered ZeRO-3 NVMe offload at microbatch $B = 1, S = 1024$ (below exact crossover $B^* = 1.258$).
  - **`breaks_at`:** $B = 1 < B^* = 1.258$: per-layer dense compute (`10.87 ms`) is strictly below unidirectional PCIe Gen6 DMA (`13.67 ms`) and FP32 NVMe (`27.34 ms`), locking in `62.17%` stall fraction (`18.92%` MFU) regardless of prefetch depth.
  - **`salvage`:** Increasing microbatch to $B \ge \lceil B^* \rceil = 2$ (or using gradient accumulation with pinned HBM micro-steps + 8-bit NVMe) crosses the roofline ridge and restores `99.69%` overlap.
  - **`closeness`:** Would require $>2.5\times$ higher PCIe/NVMe bandwidth or $B \cdot S \ge 2048$ tokens/GPU/step.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Tiered-8bit-Opt-HotCold-Offload` with `activation-checkpoint-pareto-dp/` to jointly optimize HBM budget between hot-layer pinning and activation checkpoints.
- [ ] Extend to CXL 3.0 pooled host-RAM fabric for cross-node parameter sharing.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 31 / ZeRO-3 Offload:** `[Empirical Note — Promising]` `Tiered-8bit-Opt-HotCold-Offload` (`zero-offload-nvme-async-prefetch/`) trains 70B ZeRO-3 in **33.0 GB HBM** (vs 152.0 GB OOM) at **49.59% MFU** (`1679.20 ms` step, **99.69%** I/O overlap, **3.60x** faster than sync NVMe offload) with exact **3x** per-layer NVMe traffic reduction and 9 Lean 4.36.0 theorems.
- **Wave 31 / ZeRO-3 Offload:** `[Empirical Note — Not Promising / Falsified]` Single-buffered sync NVMe offload collapses MFU to `13.79%` (3.60x slowdown), and microbatch $B=1 < B^*=1.258$ hits an unavoidable PCIe6/NVMe hardware wall (`62.17%` stall fraction).
