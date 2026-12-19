# Ledger: Exact Dynamic-Programming Selection of WS/OS/RS Systolic Array Dataflows
- **Directory:** `systolic-array-ws-os-dataflow-dp/`
- **Audit Section(s):** `Wave 61 — Exact DP Selection of WS/OS/RS Systolic Array Dataflows`
- **Verification Contract:** `python3 systolic-array-ws-os-dataflow-dp/verify.py` (`PASS`), `/usr/bin/lean systolic-array-ws-os-dataflow-dp/proofs.lean` (`PASS`), `pytest -q systolic-array-ws-os-dataflow-dp/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 61 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Exact-Viterbi-Dataflow-DP`** | `[PROMISING]` | Exact `0.0` optimality gap vs exhaustive $3^L$ search in $O(9L)$ time; dominates Fixed-WS, Fixed-OS, and Greedy with `< 1e-13` FP64 GEMM parity. | Exact (`0.0` gap, `< 1e-13`) | Uses fixed `128` SRAM tile size across all layers |
| **`Tile-CoOpt-Dataflow-DP`** | `[PROMISING]` | Joint `(dataflow, tile)` exact DP beats Alg 1 by `>= 1.15x`, D1 (Fixed-WS) by `>= 1.25x`, D2 (Fixed-OS) by `>= 1.50x`, and D3 (Greedy) by `>= 1.15x`. | Exact (`0.0` gap, `< 1e-13`) | Requires runtime-configurable SRAM tile blocking `{64, 128, 256}` |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving Bellman optimality, fixed-dataflow & tile-coopt dominance, WS/OS crossover, and `> 4,920x` search cut at `L=12`. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Fixed-WS-AllLayers`** | `[NOT PROMISING]` | Suffers systolic fill overhead & psum traffic on small-batch decode layers (`>= 1.25x` slower than Alg 2). | Exact baseline | Static WS cannot adapt to `M << array_dim` decode/expert shapes |
| **Dead End D2: `Fixed-OS-AllLayers`** | `[NOT PROMISING]` | Repeatedly reloads weights on large-batch prefill layers (`>= 1.50x` slower than Alg 2). | Exact | Static OS forfeits `M`-way weight reuse during prefill |
| **Dead End D3: `Greedy-PerLayer-IgnoreTransition`** | `[NOT PROMISING]` | Ignores inter-layer layout repacking cost `T(d_{l-1}, d_l)`, thrashing layouts (`>= 1.15x` slower than Alg 2). | Exact | Locally optimal layer choices can be globally suboptimal |

## Reusable Verified Primitives (For Other Problems)
- **`solve_exact_viterbi_dp` & `solve_tile_coopt_dp`** (`systolic-array-ws-os-dataflow-dp/simulator.py`): Exact $O(L \cdot |\mathcal{S}|^2)$ Bellman/Viterbi dataflow + tile-size optimizer with exhaustive $3^L$ verifier.
- **Lean 4.36.0 Systolic DP Theorems (`systolic-array-ws-os-dataflow-dp/proofs.lean`)**: 10 zero-dependency theorems (`dp_step_le_from_ws`, `dp_step_le_from_os`, `tile_coopt_le_fixed_tile`, `dp_12layers_cuts_search_over_4920x`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D1 — Force Weight-Stationary (WS) systolic dataflow on every layer of a mixed prefill/decode/MoE model.
  - **`breaks_at`:** When batch `M <= 16` (`M << 128` array dimension) and `K >= 8192`, WS weight-fill overhead and partial-sum traffic degrade latency by `>= 1.25x` vs Alg 2.
  - **`salvage`:** WS remains optimal for large-batch prefill layers (`M >= 512`).
  - **`closeness`:** Use `Exact-Viterbi-Dataflow-DP` to switch to OS on high-$K$ small-batch layers.
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D2 — Force Output-Stationary (OS) systolic dataflow on every layer.
  - **`breaks_at`:** On large-batch prefill layers (`M = 1024, K = 4096, N = 4096..11008`), OS reloads weights `ceil(M / tile) >= 8` times from HBM (`>= 1.50x` slower than Alg 2).
  - **`salvage`:** OS remains optimal for decode GEMV and high-$K$ reductions.
  - **`closeness`:** Pair OS decode layers with WS prefill layers via exact DP (`Tile-CoOpt-Dataflow-DP`).
- **`kind`:** `false_step`
  - **`strategy`:** Dead End D3 — Greedily pick `argmin_d C(l, d)` per layer while ignoring inter-layer layout-repacking cost `T(d_{l-1}, d_l)`.
  - **`breaks_at`:** On alternating-shape graphs (`M = 1024 <-> 512`), greedy flips dataflows every layer, paying `1.4x` activation transpose/SRAM-flush cost that exceeds single-layer compute savings (`>= 1.15x` slower than Alg 2).
  - **`salvage`:** Per-layer cost model `layer_dataflow_cycles` is exact and reusable.
  - **`closeness`:** Include `transition_cycles(prev_layer, d_prev, d_curr)` inside `Exact-Viterbi-Dataflow-DP`.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `Tile-CoOpt-Dataflow-DP` to DAG-structured multi-branch graphs (e.g., residual + parallel attention/FFN branches) via treewidth-bounded dynamic programming.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 61 (Exact DP Selection of WS/OS/RS Systolic Dataflows):** `[Empirical Note — Promising]` `Exact-Viterbi-Dataflow-DP` and `Tile-CoOpt-Dataflow-DP` achieve exact `0.0` optimality gap vs exhaustive $3^L$ search, `< 1e-13` FP64 GEMM parity across WS/OS/RS, `>= 1.15x–1.50x` speedups over fixed and greedy baselines, and `10` Lean 4.36.0 proofs (`systolic-array-ws-os-dataflow-dp/`).
- **Wave 61:** `[Empirical Note — Not Promising / Falsified]` Fixed-WS all-layers (`>= 1.25x` slower), Fixed-OS all-layers (`>= 1.50x` slower), and transition-blind per-layer greedy selection (`>= 1.15x` slower) are falsified (`systolic-array-ws-os-dataflow-dp/`).
