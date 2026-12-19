# Ledger: Exact ILP & Graph-Coloring Warp-Specialized Register / TMEM / SMEM Allocation for Hopper & Blackwell Megakernels
- **Directory:** `triton-warp-spec-register-alloc/`
- **Audit Section(s):** `Wave 27-28 — Compiler & Kernel Backend (Sec 5.2 / Guardrail C1 / SM90 & SM100)`
- **Verification Contract:** `python3 triton-warp-spec-register-alloc/verify.py` (`PASS`), `/usr/bin/lean triton-warp-spec-register-alloc/proofs.lean` (`PASS`), `pytest -q triton-warp-spec-register-alloc/` (`11 passed`)
- **Last Updated:** Loop 1 / Wave 27-28 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`WS-ILP-ColorAlloc` (Exact Discrete-Lattice Branch-and-Bound RF + TMEM + SMEM + Occupancy Allocator)** | `[PROMISING]` | `0` spilled registers across all 4 Hopper/Blackwell megakernels; `4.23×` over `Uniform-MaxReg` on `H100-FA3-3WG` (`(40, 224)`, `1.0000` vs `0.2367`), `3.18×` on `H100-MoE-Mega-4WG` (`(32, 168, 128)`), `15.00×` on `B200-MegaFuse-Decode` (`C=2`, `512` TMEM cols, `65,536` RF, `1.5200` vs `0.1013`), and `12.77×` on `B200-FA4-Persistent` (`C=2`, `256->256` aligned TMEM cols/CTA, `1.5200` vs `0.1190`, `+52.0%` vs Dead End D3). | Exact global optimum + `0` coloring conflicts | Optimal for up to `~6` warp-specialized roles per CTA; for huge role counts use `CliffGuard-SpectralColor` |
| **`CliffGuard-SpectralColor` (Polynomial-Time Triton JIT Pass: Chordal PEO Coloring + Power-of-2 TMEM-First Offload + Cliff-Aware 8-Reg Rebalancing)** | `[PROMISING]` | Achieves exact `0.00%` optimality gap against `WS-ILP-ColorAlloc` across all 4 benchmarks (`0` spills, identical `C`, `regs`, aligned TMEM cols, and `1.0000`/`1.5200` throughput) in polynomial $O(|V|\log|V|)$ JIT compile time. | Exact chordal coloring (`0` conflicts) + `0.00%` gap on benchmark suite | Relies on chordal SSA interval structure (holds for structured Triton IR; non-chordal unstructured CFG loops require standard Chaitin-Briggs fallback) |
| **Pure Lean 4.36.0 Core Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) verified by `/usr/bin/lean`, proving Hopper's `384*168<=65536<384*176` cliff, 512-thread uniform `<=128` cap, exact `2*256=512` TMEM + `65,536` RF packing, `52%` spill-penalty regime inversion, and `41.4%` power-of-2 TMEM fragmentation. | Exact (formal machine-checked proofs) | Unconditional over exact integer/natural SM90/SM100 hardware polytope constraints |
| **Dead End D1: Uniform Non-Warp-Specialized Register Allocation (`Uniform-MaxReg`)** | `[NOT PROMISING]` | Caps `384`-thread CTAs at `168` regs (`56` spills $\to$ `0.2367` tput, `4.23×` slower) and `512`-thread CTAs at `128` regs (`40–96` spills $\to$ `0.1013–0.3149` tput, `3.18×–15.00×` slower). | Exact hardware model + Lean Theorems 2 & 3 | Breaks whenever any consumer role chromatic number exceeds `floor(65536 / total_threads)` |
| **Dead End D2: Greedy Max-Occupancy Register Capping (`Force-2CTA-Cap`)** | `[NOT PROMISING]` | Clamping registers to `64–80` regs/thread to force `C=2` CTAs/SM triggers `144–168` inner-loop spills, collapsing throughput to `0.0684–0.1130` (`8.85×–22.24×` slower than `WS-ILP-ColorAlloc`). | Exact hardware model + Lean Theorem 8 | Breaks whenever 2-CTA spill stall cycles exceed `52%` of base tile cycles |
| **Dead End D3: Unaligned Flat TMEM Packing (`Unaligned-TMEM-Pack`)** | `[NOT PROMISING]` | Offloading all `150` accumulators on `B200-FA4-Persistent` requests `300` TMEM cols, which `tcgen05` rounds up to `512` cols (`212` stranded cols = `41.4%` waste), cutting occupancy from `C=2` to `C=1` (`1.0000` vs `1.5200` tput, `-34.2%` loss). | Exact hardware model + Lean Theorem 10 | Breaks on any Blackwell megakernel whose raw accumulator TMEM demand falls in `(256, 512)` cols |

## Reusable Verified Primitives (For Other Problems)
- **`exact_interval_coloring` & `verify_coloring`** (`triton-warp-spec-register-alloc/hw_ir.py`): Exact $O(|V|\log|V|)$ greedy-by-start interval (chordal) SSA graph coloring returning $\chi(G) = \omega(G)$ with an independent `0`-conflict verifier.
- **`align_tmem_cols_pow2` & `evaluate_allocation`** (`triton-warp-spec-register-alloc/hw_ir.py`): Exact SM90/SM100 hardware polytope checker enforcing `65,536` RF, `8`-reg `setmaxnreg` granularity, `228 KB` SMEM, `64`-warp limit, and `tcgen05` power-of-2 `{32, 64, 128, 256, 512}` TMEM column alignment.
- **`solve_ws_ilp_color_alloc` & `solve_cliffguard_spectral_color`** (`triton-warp-spec-register-alloc/allocators.py`): Exact branch-and-bound and polynomial-time warp-specialized allocators.
- **Lean 4.36.0 Register & TMEM Polytope Theorems (`triton-warp-spec-register-alloc/proofs.lean`)**: 10 reusable zero-dependency theorems (`hopper_168_reg_occupancy_cliff`, `uniform_512_threads_strict_cap_128`, `blackwell_2cta_exact_tmem_and_rf_packing`, `greedy_2cta_spill_regime_inversion`, `tmem_pow2_rounding_fragmentation_cliff`, etc.).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Use default uniform per-thread register allocation (`Uniform-MaxReg`) across all warps in a persistent warp-specialized megakernel CTA.
  - **`breaks_at`:** `384`-thread CTAs hit Hopper's exact `168`-reg cliff (`384 × 176 = 67,584 > 65,536`, `56` consumer spills, `4.23×` slower); `512`-thread CTAs are strictly capped at `128` regs/thread (`512 × 128 = 65,536`, `40–96` spills, `3.18×–15.00×` slower).
  - **`salvage`:** Uniform allocation remains adequate only for homogeneous non-warp-specialized kernels where all warps share identical live-range chromatic number $\chi \le \lfloor 65536 / N_{\text{threads}} \rfloor$.
  - **`closeness`:** Requires `setmaxnreg` asymmetric role splitting (`(40, 224)` or `(32, 168, 128)`) to reclaim wasted producer registers.
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D2 — Greedily clamp `maxrregcount` (`Force-2CTA-Cap`) to force `2` CTAs/SM occupancy regardless of inner-loop register chromatic number.
  - **`breaks_at`:** Clamping to `64–80` regs/thread forces `144–168` spilled registers inside inner MMA/softmax loops; once spill cycles exceed `52%` of base tile cycles (Lean Theorem 8), throughput collapses to `0.0684–0.1130` (`8.85×–22.24×` worse than `1`-CTA zero-spill or TMEM-offloaded `2`-CTA).
  - **`salvage`:** `2`-CTA/SM occupancy delivers a genuine `1.52×` boost ONLY when RF spills are first driven to `0` via Blackwell TMEM accumulator offloading (`B200-MegaFuse-Decode`, `B200-FA4-Persistent`).
  - **`closeness`:** Works only on memory-latency-bound small-tile kernels with $\chi \le 64$ regs/thread.
- **`kind`:** `known_barrier`
  - **`strategy`:** Dead End D3 — Offload all MMA accumulators to Blackwell TMEM as a flat byte array (`Unaligned-TMEM-Pack`) without tiling to `tcgen05` power-of-2 column boundaries (`{32, 64, 128, 256, 512}`).
  - **`breaks_at`:** On `B200-FA4-Persistent`, offloading all `150` accumulators requests `300` TMEM cols, which hardware rounds up to `512` cols (`212` stranded cols = `41.4%` waste, Lean Theorem 10), forcing occupancy from `C=2` down to `C=1` (`1.0000` vs `1.5200` tput, `-34.2%` throughput loss).
  - **`salvage`:** Capping TMEM offload at the largest power-of-2 column budget that preserves `C=2` (`256` cols/CTA = `128` accum regs) and absorbing the remaining `22` accum regs inside RF (`86 <= 88` regs) achieves `0` spills and `1.52×` throughput.
  - **`closeness`:** Only avoided if future Rubin `tcgen06` hardware supports non-power-of-2 32-column-granular TMEM allocation without power-of-2 rounding.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `CliffGuard-SpectralColor` to Rubin SM110 `384 KB` (`768`-col) TMEM and verify 3-CTA/SM persistent megakernel packing.
- [ ] Couple `WS-ILP-ColorAlloc` with live-range splitting across barrier phases (`mbarrier`) for non-interval CFG loops.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 5.2 / Guardrail C1:** `[Empirical Note — Promising]` `WS-ILP-ColorAlloc` (exact branch-and-bound) and `CliffGuard-SpectralColor` (polynomial-time Triton JIT pass, `0.00%` optimality gap) achieve `0` register spills across Hopper SM90 (`3.18×–4.23×` over uniform allocation) and Blackwell SM100 (`12.77×–15.00×` over uniform, `1.52×` 2-CTA TMEM packing, `triton-warp-spec-register-alloc/`).
- **Section 5.2:** `[Empirical Note — Not Promising / Falsified]` Uniform register allocation (`40–96` spills), greedy `Force-2CTA-Cap` (`144–168` spills, `8.85×–22.24×` collapse), and unaligned flat TMEM packing (`300 -> 512` cols = `41.4%` stranded waste, `-34.2%` throughput loss) are falsified with exact SSA coloring and 10 Lean 4.36.0 proofs (`triton-warp-spec-register-alloc/`).
