# Ledger: PagedAttention v3 Block Size Optimization (Fragmentation vs TMA Efficiency)
- **Directory:** `paged-attention-v3-block-size-opt/`
- **Audit Section(s):** `Wave 64 — PagedAttention v3 Block Size Optimization`
- **Verification Contract:** `python3 paged-attention-v3-block-size-opt/verify.py` (`PASS`), `/usr/bin/lean paged-attention-v3-block-size-opt/proofs.lean` (`PASS`), `pytest -q paged-attention-v3-block-size-opt/` (`7 passed`)
- **Last Updated:** Loop 1 / Wave 64 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Analytical-TMA-Frag-Pareto-BOpt`** | `[PROMISING]` | Selects $B^*=16$ (short), $32$ (medium), $64$ (long); `>= 1.50x` throughput over `B=8` (D1), `>= 1.60x` over `B=24` (D3), `>= 1.15x` over `B=64` (D2) on short turns. | Exact (`< 1e-13` FP64) | Optimal among static single-block-size pools when workload length variance is moderate |
| **`Dual-Tier-Adaptive-PagePool`** | `[PROMISING]` | Holds fragmentation `< 2.6%` (`< 1.5%` on mixed Zipfian) while maintaining bulk TMA efficiency; strictly beats all static $B$ on mixed Zipfian traffic. | Exact (`< 1e-13` FP64) | Adds `~1.2%` page-tier dispatch overhead; best for heterogeneous length mixes |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving exact fragmentation bounds, 4x page-table inflation at `B=8`, and `> 9x` tail waste cut. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Static-MicroBlock-B8`** | `[NOT PROMISING]` | TMA efficiency drops to `0.56` with `4x` page-table entries vs `B=32`; `>= 1.50x` lower decode throughput. | Exact | TMA descriptor amortization and page-table indirection wall |
| **Dead End D2: `Static-JumboBlock-B64`** | `[NOT PROMISING]` | `>= 15%` (up to `32.3%` at `L=130`) KV internal fragmentation on short turns, degrading capacity-scaled throughput by `>= 1.15x`. | Exact | Severe tail waste when mean sequence length $\bar{L} < 400$ |
| **Dead End D3: `Unaligned-Arbitrary-B24`** | `[NOT PROMISING]` | `1.28x` unaligned HBM sector read amplification + integer-div indexing overhead; `>= 1.60x` slower throughput. | Exact | Hardware TMA box-swizzle requires power-of-two tile alignment |

## Reusable Verified Primitives (For Other Problems)
- **`select_analytical_optimal_b` & `eval_dual_tier_adaptive_pool`** (`paged-attention-v3-block-size-opt/simulator.py`): Closed-form TMA-vs-fragmentation block selector and dual-tier bulk+tail allocator.
- **`paged_attention_online_softmax`** (`paged-attention-v3-block-size-opt/simulator.py`): Exact FP64 variable-block-size online-softmax attention kernel.
- **Lean 4.36.0 Paged Block Theorems (`paged-attention-v3-block-size-opt/proofs.lean`)**: 10 zero-dependency theorems (`frag_strictly_lt_block_size`, `alloc_divisible_by_block`, `dual_tier_tail_cuts_waste_over_9x`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Use static micro-blocks `B=8` globally to minimize KV internal fragmentation.
  - **`breaks_at`:** At `B=8`, Hopper/Blackwell TMA async bulk-load efficiency drops to `0.56` and page-table entries quadruple vs `B=32`, cutting decode throughput by `>= 1.50x` across all length regimes.
  - **`salvage`:** `B=8` remains valuable exclusively as a tail-tier page size in `Dual-Tier-Adaptive-PagePool`.
  - **`closeness`:** Pair `B=8/16` tail pages with `B=32/64` bulk prefix pages.
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D2 — Use static jumbo blocks `B=64` globally to maximize TMA burst efficiency.
  - **`breaks_at`:** On short chat/agent workloads ($\bar{L} \approx 140$), `B=64` wastes `>= 15%` (`32.3%` at `L=130`) of HBM KV capacity in final-block internal fragmentation, reducing max batch concurrency and throughput by `>= 1.15x`.
  - **`salvage`:** `B=64` is strictly optimal for long-context prefix blocks ($\bar{L} \ge 2048$).
  - **`closeness`:** Gate `B=64` to prefix pages only and use `B=16` or Dual-Tier tail packing for short sequences.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D3 — Use non-power-of-two block size `B=24` to compromise between `B=16` and `B=32`.
  - **`breaks_at`:** Non-power-of-two tiles straddle 128B/256B TMA swizzle boxes (`1.28x` sector read amplification) and replace bit-shift page indexing with integer division, losing `>= 1.60x` throughput.
  - **`salvage`:** Exact online-softmax math still holds for arbitrary `B`.
  - **`closeness`:** Restrict all KV block sizes to powers of two (`{8, 16, 32, 64}`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Combine `Dual-Tier-Adaptive-PagePool` with FP8 KV quantization to push effective TMA burst size down to `B_bulk=32` at full `0.98` HBM3e saturation.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 64 (PagedAttention v3 Block Size Opt):** `[Empirical Note — Promising]` `Analytical-TMA-Frag-Pareto-BOpt` and `Dual-Tier-Adaptive-PagePool` hold fragmentation `< 2.6%` while achieving `>= 1.50x` throughput over `B=8` and `>= 1.60x` over unaligned `B=24` with `< 1e-13` FP64 parity and `10` Lean 4.36.0 proofs (`paged-attention-v3-block-size-opt/`).
- **Wave 64:** `[Empirical Note — Not Promising / Falsified]` Static `B=8` (`>= 1.50x` TMA slowdown), static `B=64` on short turns (`>= 15%` KV waste), and unaligned `B=24` (`1.28x` sector amplification) are falsified (`paged-attention-v3-block-size-opt/`).
