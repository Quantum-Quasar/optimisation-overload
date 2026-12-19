# Graveyard: Failed & Rejected Designs for PagedAttention Block Sizing

All failure modes below are quantitatively verified in `sim.py` (`probe_graveyard_failures()`) and checked by `verify.py` / `test_optpage.py`.

---

## G1: Contiguous Pre-Allocation (`max_seq_len = 4096`)
- **Kind:** `known_barrier`
- **Strategy:** Reserve a contiguous `max_seq_len = 4096`-token KV buffer per active request to achieve `1.000` HBM coalescing and zero page-table indirection.
- **Breaks at:** Real-world bimodal (`mean_len = 586.4`) and log-normal (`mean_len = 405.4`) workloads. Wastes **`85.68%`** (bimodal) to **`90.10%`** (log-normal) of KV HBM, capping concurrency at **`119.2` sequences** vs **`811.3`** (`6.81x` less batch capacity) and collapsing throughput to **`9,805.6 tok/s`** (**`3.69x` slower** on bimodal, **`5.08x` slower** on log-normal than `OptPage B_blk* = 32`).
- **Salvage:** Only viable when all requests have fixed identical length `L == L_max` (offline fixed-length benchmarking).

## G2: Tiny Pages (`B_blk = 4`) to Minimize Internal Fragmentation
- **Kind:** `hardware_wall`
- **Strategy:** Shrink block size to `B_blk = 4` tokens so internal tail fragmentation drops to `0.26%` (`1.5` tokens/seq on bimodal).
- **Breaks at:** HBM 128B cache-line boundary (`4 * 16B = 64B < 128B`, proved in `cacheline_coalescing_waste_tiny_block`). Cache-line coalescing collapses to **`50.0%`**, and page-table indirections explode to **`146.99` blocks/seq** (`7.8x` higher than `B_blk = 32`, `4.0x` higher than `B_blk = 16`). Decode step latency balloons to `34.48 ms` vs `22.42 ms`, losing **`-33.44%` throughput** (`24,086.4` vs `36,187.9 tok/s`).
- **Salvage:** Enforce a hard lower bound `B_blk >= 8` (128B cache-line aligned) in any HBM3 PagedAttention kernel.

## G3: Huge Pages (`B_blk = 128`) on Short-Turn Chat / Tool-Call Workloads
- **Kind:** `regime_inversion`
- **Strategy:** Use huge `B_blk = 128` pages everywhere to maximize HBM coalescing (`0.993`) and minimize block-table entries (`1.02` blocks/seq).
- **Breaks at:** Short-chat workload (`mean_len = 54.9` tokens). Every short sequence wastes `~76.2` tokens on average (**`58.11%` internal tail fragmentation** vs `5.99%` at `B_blk* = 8`), slashing max concurrent batch from `8,356.7` to `3,723.8` (`-55.4%`) and losing **`-34.17%` throughput** (`240,483.1` vs `365,295.8 tok/s`).
- **Salvage:** Select `B_blk*` adaptively as a function of `sqrt(mean_len)` (Theorem 9: `B_blk* = 8` for short chat, `B_blk* = 32` for bimodal/log-normal serving).

## G4: Static Huge Pages (`B_blk = 128`) on Bimodal / Log-Normal Serving
- **Kind:** `overhead_exceeds_gain`
- **Strategy:** Hardcode `B_blk = 128` for mixed-length serving (`bimodal` and `lognormal`).
- **Breaks at:** `B_blk = 128` wastes **`9.48%`** KV memory on bimodal (`61.4` tokens/seq) and **`13.41%`** on log-normal (`62.8` tokens/seq), shrinking batch concurrency enough to regress throughput by **`-2.38%`** (bimodal) and **`-3.99%`** (log-normal) relative to the interior optimum `B_blk* = 32`.
- **Salvage:** `B_blk = 16–32` captures `95%–97.4%` HBM coalescing while keeping internal fragmentation below `3.8%`.
