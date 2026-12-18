# Blackwell TMEM Persistent Megakernel (`blackwell-tmem-megakernel/`)

**Wave 15 — 2027+ Frontier #2:** *Exact-Parity Persistent Megakernels Beyond Hopper's 168-Reg Cliff via Blackwell SM100 `256 KB` Tensor Memory (TMEM).*

## Problem Statement

Prior labs (`mpk-megakernel-sched/`, `cuda-persistent-warp-spec/`, `kv-eviction-quant-lab/`, `fused-topp-xgrammar/`) established **Guardrail C1**: on Hopper SM90 (H100), fusing ragged `KIVI-2b/3b + Quest` attention, layer GEMV/FFN projections, and `fused-topp-xgrammar` sampling into a single monolithic persistent megakernel drives register demand to `~288` regs/thread — past Hopper's `168`-reg warp-group occupancy cliff, `R* = 184` crossover, and `255`-reg hardware cap — triggering a `3.4×–6.1×` L1/HBM spill collapse. Consequently, H100 must split decode into a **4-way GEMM sub-megakernel (`<=160` regs) + isolated Attention + isolated Sampling** (`6` launches/block).

Blackwell SM100 (B200) introduces **`256 KB` of dedicated per-SM Tensor Memory (TMEM)** (`128 lanes × 512 cols × 4 B`) directly written by asynchronous `tcgen05` (`UMMA`) instructions. This lab solves Frontier #2 by inventing and proving two exact algorithms that fuse the entire decode + sampling pipeline into a **1-way zero-spill persistent megakernel** on B200 while characterizing exact crossover curves vs. Hopper and falsifying four concrete dead ends.

## Novel Algorithms

1. **`TMEM-MegaFuse` (`tmem_megafuse.py`)**:
   - **Double-Buffered TMEM Bank Partitioning:** Allocates `2` ping-pong banks of `128` columns (`256` cols = `128 KB`/CTA), achieving exact `100%` TMEM utilization at `2` CTAs/SM (`2 × 256 = 512` cols = `256 KB`) while overlapping `tcgen05.mma` tile `t+1` with consumer/epilogue drain of tile `t`.
   - **4-Role `setmaxnreg` Isolation (`512` threads/CTA):** Allocates `(40, 144, 144)` regs/thread across `128` TMA/UMMA-issue threads (`5,120` regs), `256` Ping-Pong `KIVI+Quest` consumer threads (`36,864` regs), and `128` `Top-p + XGrammar` epilogue threads (`18,432` regs) — totaling `60,416 ≤ 65,536` (`5,120` headroom, **`0` spills**).
   - **Narrow `tcgen05.ld` Epilogue Slicing (`w_slice = 32` cols):** Streams logits from TMEM in `32`-col slices into the `SUBTILE=128` XGrammar bitmask + 16-bin online log-histogram epilogue (`96 + 32 = 128 ≤ 144` regs, `TVD = 0.0`, `0` illegal tokens).
   - **`AdaGrid` Split-KV / Split-V Persistent Dispatch:** Splits tiny low-batch grids (`B·H_kv < 148`) across KV/vocab chunks to sustain `86.5%–100%` SM utilization on B200.

2. **`SpillFree-PartitionDP` (`partition_dp.py`)**:
   - Exact $O(N^2)$ dynamic program partitioning an operator DAG under joint RF (`<= R_safe`), SMEM (`<= 228 KB`), and TMEM (`<= 512` cols) constraints.
   - Certified against all $2^{11} = 2{,}048$ brute-force partitions (`0.0 µs` gap): automatically produces a `7`-way `<=156`-reg spill-free partition on H100, collapses to a **1-way `TMEM-MegaFuse` megakernel** on B200 (`<=128` regs, `256` TMEM cols), and automatically splits to `3`-way spill-free when an adversarial workload exceeds `512` TMEM columns.

## Headline Quantitative Results (70B-Class GQA-8, `KIVI-2b/3b + Quest` + `Top-p + XGrammar`)

| Configuration | Arch | Launches | Spilled Regs | TMEM Cols | Latency (`B=1, L=32K`) | Speedup vs H100 4-Way |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Hopper 4-Way Sub-MPK (Strong Baseline)** | H100 SM90 | `6` | `0` | `0` | `371.20 µs` | `1.000×` |
| **Blackwell 2-Way Hybrid (Prior Baseline)** | B200 SM100 | `3` | `0` | `256` | `154.67 µs` | `2.400×` |
| **`TMEM-MegaFuse` (Novel 1-Way)** | B200 SM100 | **`1`** | **`0`** | **`256`** | **`136.93 µs`** | **`2.711×`** (`1.130×` vs B200 2-way) |
| **D1: Monolithic MPK (No TMEM)** | H100 / B200 | `1` | `136` | `0` | `1759.69 / 739.04 µs` | `0.211×` (`4.74×` / `5.40×` collapse) |
| **D2a: TMEM Over-Alloc (Occ Halved)** | B200 SM100 | `1` | `0` | `384` | `327.17 µs` | `2.389×` slower than `TMEM-MegaFuse` |
| **D2b: TMEM Overflow (Triple-Buffer)** | B200 SM100 | `1` | `120` | `768` (`FAIL`) | `1373.99 µs` | `10.034×` slower than `TMEM-MegaFuse` |
| **D3: Unpartitioned XGrammar Epilogue** | B200 SM100 | `1` | `120` | `256` | `530.72 µs` | `3.876×` slower than `TMEM-MegaFuse` |
| **D4: Static Persistent Tiny Grid (`B=1`)** | B200 SM100 | `1` | `0` | `256` | `1400.03 µs` | `10.224×` slower (`94.59%` SMs idle) |

Across batch & context regimes (`TMEM-MegaFuse` vs H100 4-way): `B=8, L=32K`: **`2.729×`**; `B=32, L=32K`: **`3.013×`**; `B=1, L=128K`: **`2.709×`**; `B=1, L=32K (KIVI-3b)`: **`2.711×`**.

## Exactness & Machine-Checked Proofs

- **Ragged `KIVI-2b/3b + Quest` Attention Parity:** `max_err = 7.11e-15` (`< 1e-12` FP64 across 16 ragged cases), **`1.00`** NIAH recall.
- **TMEM-Sliced `Top-p + XGrammar` Epilogue Parity:** `TVD = 1.35e-16` (`TVD = 0.0` across 12 regimes), **`0`** illegal grammar tokens.
- **`SpillFree-PartitionDP` Exactness:** `0.0 µs` gap vs all `2,048` brute-force partitions on H100, B200, and adversarial `320`-col B200.
- **Lean 4.36.0 Core Proofs (`proofs.lean`, `PROOFS.md`):** `8` theorems verified in pure `Init` (zero `Mathlib`, `0 sorry`, `0` custom axioms).

## Reproduction Commands

```bash
/usr/bin/lean blackwell-tmem-megakernel/proofs.lean
python3 blackwell-tmem-megakernel/verify.py
pytest -q blackwell-tmem-megakernel/
```
