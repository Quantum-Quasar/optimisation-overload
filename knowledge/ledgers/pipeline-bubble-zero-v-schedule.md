# Ledger: Interleaved V-Shaped Zero-Bubble Pipeline Schedule (ZB-V) with Straggler Resilience
- **Directory:** `pipeline-bubble-zero-v-schedule/`
- **Audit Section(s):** `Wave 36 — Zero-Bubble Pipeline Parallelism & Straggler Resilience`
- **Verification Contract:** `python3 pipeline-bubble-zero-v-schedule/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `A1: ZB-V-Symmetric-Memory` | `[PROMISING]` | **1.00x** exact stage memory symmetry (**2.00x** peak mem cut vs 1F1B); **0.1%–0.3%** healthy bubble ($P=8..16$) | Yes (`2.45e-16` relL2) | Without stealing, a 30% straggler inflates bubble to 23.2% |
| `A2: ZB-V-Elastic-W-Steal` | `[PROMISING]` | Caps 30% straggler bubble at **8.2%–8.3%** (**1.27x** vs F2, **1.38x** vs F1); exact 1.00x mem symmetry; 0 staleness | Yes (`2.45e-16` relL2) | Requires shadow half-chunk weights on adjacent stages; saturates if $\ge 3$ adjacent stages stall simultaneously |
| `F1: Standard 1F1B` | `[NOT PROMISING]` | **17.9%–19.0%** healthy bubble (**33.4%** straggler); **8x–16x** stage memory imbalance | Yes | Linear $O(P)$ bubble and stage-0 activation bottleneck |
| `F2: Rigid Static ZB` | `[NOT PROMISING]` | **27.5%–27.8%** bubble under 30% straggler; asymmetric $P:1$ memory | Yes | Rigid barrier slots propagate straggler stalls across all downstream stages |

## Reusable Verified Primitives (For Other Problems)
- **`V-Shape Exact Activation-Memory Symmetry Invariant`**: $(P - s) + s = P$ half-chunks across all stages $s < P$ (`proofs.lean::zbv_memory_symmetry_exact`), halving peak HBM vs 1F1B (`zbv_halves_peak_memory_vs_1f1b`). Lives in `pipeline-bubble-zero-v-schedule/simulator.py::simulate_zb_v_symmetric`.
- **`Elastic W-Pool Peer Microbatch Stealing`**: Offloads $x = \frac{\delta}{1 + h(1+\delta)}$ of deferred $W$ work to $h \in \{1, 2\}$ adjacent stages (`proofs.lean::elastic_w_steal_beats_unassisted_straggler`). Lives in `pipeline-bubble-zero-v-schedule/simulator.py::simulate_zb_v_elastic_steal`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** Standard 1F1B pipeline schedule (`F1_Standard_1F1B`).
  - **`breaks_at`:** Pipeline depth $P \ge 4$ where stage 0 must hold $P$ full activations while stage $P-1$ holds $1$ ($2.00\times$ higher peak HBM than ZB-V) and bubble exceeds $17.9\%$ at $M=4P$.
  - **`salvage`:** Simple single-chunk memory layout without virtual stage splitting.
  - **`closeness`:** Only reasonable when $P \le 2$ and $M \gg 16P$ with abundant HBM headroom.
- **`kind`:** `regime_inversion`
  - **`strategy`:** Rigid static zero-bubble schedule (`F2_Rigid_ZB_Static`) without dynamic $W$-slack absorption or peer stealing.
  - **`breaks_at`:** Single-stage straggler slowdown $\ge 15\%$ (at $30\%$, bubble jumps from $3.5\%$ to $27.5\%$–$27.8\%$ due to barrier ripple).
  - **`salvage`:** $B/W$ backward splitting and dependency-free $W$-pool concept are directly reused by A1/A2.
  - **`closeness`:** Achieves near-zero bubble only on deterministic jitter-free hardware with identical per-stage latencies.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `A2: ZB-V-Elastic-W-Steal` with FP4/FP8 activation checkpointing and NVLS multicast DP AllGather for 100K-GPU training.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 36 (Zero-Bubble Pipeline Parallelism):** `[Empirical Note — Promising]` ZB-V with exact 1.00x activation-memory symmetry (2.00x peak mem cut) + elastic W-pool peer stealing cuts healthy bubble to 0.1%–0.3% and caps 30% straggler bubble at 8.2%–8.3% (1.27x vs rigid ZB, 1.38x vs 1F1B; 9 Lean 4 theorems). `[Empirical Note — Not Promising]` Rigid static ZB collapses to 27.8% bubble under a 30% straggler.
