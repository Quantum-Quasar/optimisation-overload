# `hbm4-2048bit-channel-sched` — HBM4 2048-bit Wide-Interface Per-Channel Command Scheduling

## Problem Statement
Autoregressive LLM decode GEMV ($y = W x$) is strictly memory-bandwidth-bound. While JEDEC HBM4 doubles per-stack interface width to **2048 bits** (32 channels × 2 pseudo-channels = 64 PCs/stack, 16.38 TB/s across 8 stacks), naive row-major address mapping, closed-page auto-precharge, and synchronized all-bank refresh (`REFab`) leave 30%–85% of peak HBM4 bandwidth stranded on `tCCD_L` bank-group conflicts, `tRP + tRCDRD` row-miss stalls, and global refresh freezes.

## Algorithms & Baselines Tested
- **Novel Algorithm 1 (`BG-XOR-Swizzled-FRFCFS`):** Bijective bank-group XOR swizzling `(col ^ (row & 3)) & 3` + per-PC FR-FCFS open-page scheduling + staggered per-bank refresh (`REFsb`). Eliminates 100% of `tCCD_L` bank-group conflicts (`0.0%` conflict rate).
- **Novel Algorithm 2 (`Lookahead-Precharge-PC-Interleave`):** Adds deterministic tile-boundary lookahead precharge/activate across the 4 bank groups + dual-PC command interleaving, hiding 100% of steady-state `tRP + tRCDRD` behind the 128-cycle 4-BG super-row burst stream (`> 97%` peak HBM4 bandwidth utilization).
- **Dead End D1 (`Naive-RowMajor-FCFS-NoSwizzle`):** Power-of-2 stride aliasing hits `tCCD_L` on >95% of bursts + frequent row misses (`~20%` BW utilization).
- **Dead End D2 (`ClosedPage-AutoPrecharge-All`):** Closes row buffer after every 64B burst (`~20%` BW utilization, `>= 4.5x` slower than Alg 2).
- **Dead End D3 (`AllBank-Refresh-SyncStall`):** Synchronized `REFab` at high-temp 2x refresh rate stalls all 32 channels simultaneously (`~25%` refresh stall overhead, `>= 1.4x` slower than Alg 2).

## Reproduction
```bash
python3 hbm4-2048bit-channel-sched/verify.py
/usr/bin/lean hbm4-2048bit-channel-sched/proofs.lean
pytest -q hbm4-2048bit-channel-sched/
```
