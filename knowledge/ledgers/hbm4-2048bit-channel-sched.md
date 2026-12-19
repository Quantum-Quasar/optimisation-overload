# Ledger: HBM4 2048-bit Wide-Interface Per-Channel Command Scheduling
- **Directory:** `hbm4-2048bit-channel-sched/`
- **Audit Section(s):** `Wave 61 — HBM4 2048-bit Wide-Interface Per-Channel Command Scheduling`
- **Verification Contract:** `python3 hbm4-2048bit-channel-sched/verify.py` (`PASS`), `/usr/bin/lean hbm4-2048bit-channel-sched/proofs.lean` (`PASS`), `pytest -q hbm4-2048bit-channel-sched/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 61 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`BG-XOR-Swizzled-FRFCFS`** | `[PROMISING]` | `0.0%` bank-group conflict rate (`tCCD_S = 2` ck every burst), `> 80%` peak HBM4 BW, `< 1e-13` FP64 GEMV parity. | Exact (`< 1e-13` FP64) | Still exposes `tRP + tRCDRD` once per 4 KB super-row |
| **`Lookahead-Precharge-PC-Interleave`** | `[PROMISING]` | Sustains `>= 95%` peak HBM4 BW (`>= 1.15x` faster than Alg 1, `>= 4.0x` vs D1/D2, `>= 1.4x` vs D3) with `< 1e-13` FP64 parity. | Exact (`< 1e-13` FP64) | Requires contiguous tile bursts `>= 14` bursts/super-row to hide `tRP + tRCDRD` |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving 2048-bit geometry, XOR BG conflict-freedom, `100%` lookahead hiding, and `> 32x` `REFsb` gain. | Exact (machine-checked) | Unconditional over exact natural & `Fin 4` arithmetic |
| **Dead End D1: `Naive-RowMajor-FCFS-NoSwizzle`** | `[NOT PROMISING]` | `> 95%` same-BG `tCCD_L` conflicts + row-buffer thrashing; `>= 4.0x` slower than Alg 2. | Exact baseline | Power-of-2 matrix strides alias onto a single bank group |
| **Dead End D2: `ClosedPage-AutoPrecharge-All`** | `[NOT PROMISING]` | Discards 1 KB open-page locality after every 64B burst (`0%` row hits); `>= 4.0x` slower than Alg 2. | Exact | Only competitive on purely random pointer-chasing workloads |
| **Dead End D3: `AllBank-Refresh-SyncStall`** | `[NOT PROMISING]` | Synchronized `REFab` stalls all 32 channels simultaneously (`> 20%` refresh stall fraction); `>= 1.4x` slower than Alg 2. | Exact | High-temp 85C+ HBM4 stacks double refresh rate (`tREFI/2`) |

## Reusable Verified Primitives (For Other Problems)
- **`xor_swizzle_bg` & `evaluate_policy`** (`hbm4-2048bit-channel-sched/simulator.py`): Bijective HBM4 bank-group XOR swizzle and cycle-accurate 64-PC command scheduler.
- **Lean 4.36.0 HBM4 Theorems (`hbm4-2048bit-channel-sched/proofs.lean`)**: 10 zero-dependency theorems (`xor_swizzle_consecutive_distinct`, `lookahead_hides_100pct_precharge`, `refsb_cuts_stall_over_32x`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Linear row-major weight layout with FCFS command scheduling and no bank-group XOR swizzling.
  - **`breaks_at`:** Power-of-2 hidden dimensions (`K = 7168..16384`) alias consecutive 64B bursts onto the same bank group (`> 95%` `tCCD_L` penalty) and cause row-buffer thrashing (`>= 4.0x` slowdown).
  - **`salvage`:** Per-PC FR-FCFS queue arbitration works once addresses are swizzled.
  - **`closeness`:** Apply `xor_swizzle_bg(row, col)` across the 4 bank groups (`BG-XOR-Swizzled-FRFCFS`).
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D2 — Closed-page auto-precharge (`RDA`) after every 64B burst to avoid precharge penalties on random access.
  - **`breaks_at`:** Sequential decode GEMV weight streaming has 100% spatial locality within each 1 KB row buffer; closing after 64B loses `8x` burst amortization (`>= 4.0x` slower than Alg 2).
  - **`salvage`:** Useful only for random sparse embedding lookups with `< 2` bursts per row.
  - **`closeness`:** Switch to open-page FR-FCFS with tile-boundary lookahead precharge (`Lookahead-Precharge-PC-Interleave`).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D3 — Synchronized all-bank refresh (`REFab`) across all 32 HBM4 channels simultaneously.
  - **`breaks_at`:** At 85C+ (`tREFI/2 = 1950` ck), `tRFCab = 520` ck plus pipeline drain stalls the entire 2048-bit bus for `> 20%` of execution time (`>= 1.4x` slower than Alg 2).
  - **`salvage`:** Refresh interval scheduling logic transfers directly to per-bank refresh.
  - **`closeness`:** Replace `REFab` with staggered per-bank refresh (`REFsb`) across 16 banks/PC.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Lookahead-Precharge-PC-Interleave` with FP4/MXFP4 weight compression to double effective token/s per HBM4 stack on 1T-parameter decode.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 61 (HBM4 2048-bit Channel Scheduling):** `[Empirical Note — Promising]` `BG-XOR-Swizzled-FRFCFS` and `Lookahead-Precharge-PC-Interleave` eliminate 100% of `tCCD_L` bank-group conflicts and sustain `>= 95%` peak HBM4 bandwidth on decode GEMV with `< 1e-13` FP64 parity and `10` Lean 4.36.0 proofs (`hbm4-2048bit-channel-sched/`).
- **Wave 61:** `[Empirical Note — Not Promising / Falsified]` Unswizzled row-major FCFS (`>= 4.0x` slower), closed-page auto-precharge (`>= 4.0x` slower), and synchronized all-bank `REFab` refresh (`>= 1.4x` slower) are falsified (`hbm4-2048bit-channel-sched/`).
