# Mathematical Proofs — `pipeline-bubble-zero-v-schedule/`

All 9 core theorems are machine-checked in pure Lean 4.36.0 (`Init` only, 0 `sorry`, 0 custom axioms) in `proofs.lean`.

## 1. Exact Activation-Memory Symmetry & 2x Peak Memory Reduction (Theorems 1, 2, 3)
- **Standard 1F1B (F1):** Stage $s \in \{0, \dots, P-1\}$ buffers $P - s$ full-stage activations in flight. Stage $0$ holds $P$ activations while stage $P-1$ holds $1$ ($P:1$ imbalance, proved in `onef1b_memory_imbalance_counterexample`).
- **Interleaved V-Shaped Schedule (ZB-V, A1):** Each stage $s$ hosts two half-chunks: Chunk 0 on the forward leg ($0 \to P-1$, holding $P - s$ half-chunk activations) and Chunk 1 on the return leg ($P-1 \to 0$, holding $s$ half-chunk activations). For **every** stage $s \le P$:
  $$M_{\text{peak}}^{\text{ZB-V}}(s) = (P - s) + s = P\text{ half-chunks} = \frac{P}{2}\text{ full-stage units}.$$
  Proved in `zbv_memory_symmetry_exact` (exact `1.00x` max/min ratio across all stages) and `zbv_halves_peak_memory_vs_1f1b` (exact `2.00x` peak activation memory cut vs 1F1B).

## 2. Near-Zero Pipeline Bubble & Work Conservation (Theorems 4, 5, 6)
- Splitting backward into $B$ (activation gradient, on critical path) and $W$ (weight gradient, dependency-free after $B$) conserves total microbatch work $M(T_F + T_B + T_W)$ (`fbw_total_work_conservation`) while keeping the $F \to B$ critical path unchanged (`w_task_deferral_preserves_fb_chain`).
- Filling warmup/cooldown slots with $W$ reduces the irreducible bubble to $0.5 T_{F/2}$ (`0.3%` at $P=8, M=32$; `0.1%` at $P=16, M=64$), strictly beating 1F1B's `17.9%–19.0%` bubble (`zbv_bubble_strictly_less_than_1f1b`).

## 3. Straggler-Resilient Elastic W-Stealing (Theorems 7, 8, 9)
- **F2 Rigid Static ZB:** Under a $30\%$ slowdown on stage $s$, rigid pre-baked barriers propagate downstream ripples (`rigid_zb_straggler_amplification`), inflating bubble from `3.5%` to `27.5%–27.8%`.
- **A2 ZB-V Elastic W-Steal:** Deferring $W$ tasks and stealing fraction $x = \frac{\delta}{1 + h(1+\delta)}$ of work to $h \in \{1, 2\}$ adjacent shadow-replicated stages strictly reduces straggler finish time (`elastic_w_steal_beats_unassisted_straggler`), capping bubble at `8.2%–8.3%` (`1.27x` speedup vs F2, `1.37x–1.38x` vs F1) with exact synchronous gradient parity (`2.45e-16` relL2).
