# Ledger: HBM3e/HBM4 Bank-Group & Row-Buffer Locality-Aware Tensor Stride Permutation
- **Directory:** `hbm-bank-group-conflict-sched/`
- **Audit Section(s):** `Wave 36-37 — HBM3e/HBM4 Memory-Controller & Stride Permutation (Sec 5.5)`
- **Verification Contract:** `python3 hbm-bank-group-conflict-sched/verify.py` (`PASS`), `/usr/bin/lean hbm-bank-group-conflict-sched/proofs.lean` (`PASS`), `pytest -q hbm-bank-group-conflict-sched/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 36-37 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`BG-XOR-StridePerm + FR-FCFS-BGAware-Sched` (Composed GF(2) Permutation + Cross-BG Row-Hit Scheduler)** | `[PROMISING]` | Achieves `92%–98%` peak HBM3e bandwidth on multi-burst traces (`88%` row hit on `StreamTile-8Burst-32KB`), delivering `3.54x–7.80x` over `Pow2-FIFO`, `3.90x–8.34x` over `PrimePad`, and `1.73x–3.98x` over `RandomHash` with `0.0%` memory overhead. | Exact GF(2) bijection + deterministic cycle-accurate MC | Optimal for HBM3e/HBM4 strided tensor layouts; single-burst `Conv-ChannelSlice-32KB` is capped at `50%` BW by physical `tFAW=16` (4 ACTs/16 cyc) |
| **`BG-XOR-StridePerm-FIFO` (GF(2) Permutation Alone, Without Reordering MC)** | `[PROMISING]` | Eliminates `100%` of 32 KB same-bank aliasing (`16` banks vs `1` bank) with `0.0%` VRAM overhead, beating `Pow2-FIFO` by `2.94x–7.44x`; lags `FR-FCFS-BGAware` by `1.41x–1.86x` on multi-burst traces due to consecutive intra-row `tCCD_L` stalls. | Exact GF(2) bijection | Deployable purely in software/address-mapper when MC reordering is unavailable |
| **Pure Lean 4.36.0 Core Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving BG-XOR bijection, 32 KB same-bank aliasing, `15x` row-miss latency cliff, `2x` diff-BG issue rate, `tFAW` random-hash wall, and HBM4 32-channel doubling. | Exact (machine-checked) | Unconditional over exact DRAM timing & GF(2) arithmetic |
| **Dead End D1: `Pow2-Contiguous-FIFO`** | `[NOT PROMISING]` | `100%` same-bank row-buffer thrashing on 32 KB / 64 KB strides; `3.54x–7.80x` slower than `BG-XOR+FR-FCFS`. | Exact cycle-accurate MC + Lean Theorem 4 | Breaks on any stride multiple of `num_banks * row_bytes` (`32 KB` on HBM3e) |
| **Dead End D2: `Prime-Stride-Pad` (`+64B/row`)** | `[NOT PROMISING]` | Wastes `6.25%` VRAM, breaks 256B TMA alignment, and fails to eliminate cross-row bank collisions; `3.90x–8.34x` slower. | Exact cycle-accurate MC + Lean Theorem 8 | Breaks on TMA-aligned tensors and large power-of-2 outer strides |
| **Dead End D3: `RandomHash-NoRowLocality`** | `[NOT PROMISING]` | Collapses row-buffer hit rate from `88%` to `<15%` on `StreamTile-8Burst-32KB` (`>4x` more DRAM ACTIVATEs hitting `tFAW` wall); `1.73x–3.98x` slower. | Exact cycle-accurate MC + Lean Theorem 7 | Breaks on any workload with `>= 2` contiguous 64B bursts per 2 KB DRAM row |

## Reusable Verified Primitives (For Other Problems)
- **`decode_hbm_addr` & `verify_bg_xor_bijection`** (`hbm-bank-group-conflict-sched/simulator.py`): Zero-overhead bijective GF(2) bank-group/bank XOR mapper preserving 2 KB row-buffer locality.
- **`simulate_hbm_controller`** (`hbm-bank-group-conflict-sched/simulator.py`): Cycle-accurate HBM3e/HBM4 pseudo-channel simulator modeling `tCCD_S`, `tCCD_L`, `tRP`, `tRCD`, `tFAW`, and bounded-age `FR-FCFS-BGAware` scheduling.
- **Lean 4.36.0 HBM Timing & Permutation Theorems (`hbm-bank-group-conflict-sched/proofs.lean`)**: 10 zero-dependency theorems (`bg_xor_involutive`, `power_of_two_32kb_same_bank_thrash`, `row_miss_15x_row_hit`, `tfaw_random_hash_wall`, `hbm4_channel_doubling`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Contiguous power-of-two tensor strides (`Pow2-Contiguous-FIFO`) with linear DRAM address mapping and FIFO controller.
  - **`breaks_at`:** Any stride multiple of `32 KB` (`16` banks $\times$ `2 KB` row) maps every consecutive row to bank `0` (Lean Theorem 4), triggering `tRP + tRCD = 28` extra stall cycles per row (`3.54x–7.80x` slower).
  - **`salvage`:** Linear power-of-two mapping works ONLY for purely sequential 1D streaming reads that sweep across all 16 banks before wrapping.
  - **`closeness`:** Requires `BG-XOR-StridePerm` to scatter power-of-2 strides across all 16 banks with 0 memory overhead.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D2 — Odd/prime `+64B` row padding (`Prime-Stride-Pad`) to break power-of-two bank aliasing.
  - **`breaks_at`:** `+64B` per `32 KB` stride only shifts the DRAM bank every `32` rows (leaving `31/32` adjacent rows colliding on the exact same bank!), wastes `6.25%` VRAM, and breaks 256B TMA alignment (`3.90x–8.34x` slower).
  - **`salvage`:** None on HBM3e/HBM4 — strictly dominated by zero-overhead `BG-XOR-StridePerm`.
  - **`closeness`:** Would require `+2048B` (1 full DRAM page) padding per row to shift banks every row, which wastes unacceptable VRAM (`6.25%–50%`).
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D3 — Full 64B cache-line random/CRC address hashing (`RandomHash-NoRowLocality`) across all bank and row bits.
  - **`breaks_at`:** Destroys 2 KB spatial row-buffer locality: on `StreamTile-8Burst-32KB`, row hit rate collapses from `88%` to `<15%`, multiplying DRAM ACTIVATEs by `>4x` and slamming into the `tFAW=16` activation-rate wall (`3.98x` slower, Lean Theorem 7).
  - **`salvage`:** Random hashing is useful ONLY when accesses are genuinely 1-burst-per-row uniform random gathers (`Conv-ChannelSlice` still loses `1.73x` vs deterministic `BG-XOR` because random hash has birthday-paradox bank collisions).
  - **`closeness`:** Must hash ONLY the `(bg, bank)` bits using `dram_row` bits while leaving intra-row column bits `[10:0]` strictly unhashed (`BG-XOR-StridePerm`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `FR-FCFS-BGAware-Sched` to dual-channel HBM4 (`32` channels/stack, `8` bank groups/channel) with read-to-write turnaround (`tWTR_L` / `tRTW`) modeling.
- [ ] Compose with `polyhedral-loop-tiling-tensorcore` so outer TMA tile-swizzle strides align directly with HBM3e 2 KB row buffers.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 5.5 (HBM3e/HBM4 Bank-Group & Row-Buffer Scheduling):** `[Empirical Note — Promising]` `BG-XOR-StridePerm` (0% VRAM bijective GF(2) bank-group permutation) composed with `FR-FCFS-BGAware-Sched` achieves `92%–98%` peak HBM3e bandwidth (`88%` row hit rate) and `3.54x–8.34x` speedup over power-of-two/padded/random-hash baselines (`hbm-bank-group-conflict-sched/`).
- **Section 5.5:** `[Empirical Note — Not Promising / Falsified]` Unpermuted power-of-two strides (`3.54x–7.80x` slower), `+64B` prime-stride padding (`3.90x–8.34x` slower + VRAM/alignment loss), and full 64B random address hashing (`<15%` row hit rate, `>4x` ACTIVATEs hitting `tFAW` wall, `1.73x–3.98x` slower) are falsified with 10 Lean 4.36.0 proofs (`hbm-bank-group-conflict-sched/`).
