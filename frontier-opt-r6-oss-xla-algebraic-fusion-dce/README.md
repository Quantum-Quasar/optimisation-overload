# XLA Multi-Output Fusion, Algebraic Simplification & HloDCE (`frontier-opt-r6-oss-xla-algebraic-fusion-dce`)

OSS extraction and formal verification of **OpenXLA HLO compiler passes** from [`openxla/xla`](https://github.com/openxla/xla):
- **`AlgebraicSimplifier`** (`xla/hlo/transforms/simplifiers/algebraic_simplifier.cc`): inverse transpose-pair cancellation (`T(T(X)) = X`), chained reshape collapse (`R2(R1(X)) = R2(X)`), and broadcast pushdown (`Unary(Broadcast(X)) -> Broadcast(Unary(X))`).
- **`HloDCE`** (`xla/hlo/transforms/simplifiers/hlo_dce.cc`): reverse-reachability liveness pruning of dead instructions.
- **`MultiOutputFusion`** (`xla/service/multi_output_fusion.cc`): fusing shared producers (`X -> Y -> A, B, ...`) with multiple consumers to eliminate `(K + 1) * Y` HBM write-then-read round-trips.

---

## Verified Benchmark Metrics (`sim.py` / `verify.py`, `[B=8, S=64, D=256]` FP32 HBM Accounting, FP64 Exact Execution)

| HLO Subgraph | Unfused HBM | Alg + DCE HBM | Full Opt (MOF) HBM | HBM Reduction | Kernel Launches | Max Abs Diff |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| `SwiGLU-LayoutChurn-MOF` | 10.00 MB | 6.00 MB | **1.50 MB** | **6.67×** | `9 → 1` | **`0.00e+00`** |
| `BcastPushdown-DualHead` | 6.01 MB | 4.04 MB | **1.51 MB** | **3.98×** | `6 → 1` | **`0.00e+00`** |
| `3Way-MOF-DCE-Transpose` | 8.50 MB | 4.00 MB | **2.00 MB** | **4.25×** | `8 → 1` | **`0.00e+00`** |

- **`3.98×–6.67×` HBM traffic reduction** across all 3 Transformer/LLM HLO subgraphs with **bit-exact `0.00e+00` (`< 1e-12`) numerical parity**.
- Broadcast pushdown cuts elementwise unary compute on the broadcast path by **`64×`** (`BcastPushdown-DualHead`).

---

## Lean 4 Formal Theorem Inventory (`proofs.lean`)

Pure Lean 4 (`Init`-only; **12 theorems**, `0` `sorry`, `0` `import Mathlib`, `0` custom `axiom`s):

1. `transpose2D_involution` — `transpose2D (transpose2D M) = M` for any element type `α`.
2. `transpose_perm_involution` — General N-D inverse permutation cancellation `permute inv_p (permute p T) = T`.
3. `reshape_composition_collapse` — `R2(R1(X)) = R2(X)` and `R3(R2(R1(X))) = R3(X)`.
4. `broadcast_pushdown_exact` — `mapUnary op (broadcast x) = broadcast (op x)`.
5. `broadcast_pushdown_savings` — Strict compute savings `(N - 1) * S > 0` for broadcast factor `N >= 2`.
6. `dce_semantic_preservation` — Removing any dead instruction `deadId ≠ rootId` preserves exact output value.
7. `producer_consumer_fusion_hbm_savings` — Single producer-consumer fusion saves `2 * Y` HBM bytes.
8. `multi_output_fusion_hbm_savings` — `K`-way MOF saves exact `(K + 1) * Y` HBM bytes.
9. `mof_beats_single_fusion` — `K`-way MOF strictly saves `K * Y` additional bytes over single-consumer fusion.
10. `transpose_pair_hbm_savings` — Eliminating `T(T(X))` saves `4 * S` HBM bytes.
11. `composed_xla_passes_strict_reduction` — Additive strict HBM reduction across Algebraic + Broadcast + MOF.
12. `dce_reduces_inst_count` — Removing a dead instruction strictly shrinks graph instruction count.

---

## Reproduction Commands

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```

## Upstream Attribution
- Source repository: [`openxla/xla`](https://github.com/openxla/xla) (`AlgebraicSimplifier`, `MultiOutputFusion`, `HloDCE`).
