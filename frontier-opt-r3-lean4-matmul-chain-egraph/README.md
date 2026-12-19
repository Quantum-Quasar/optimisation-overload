# Lean 4 Formally Verified Matrix-Chain Association & Transformer-Graph FLOP Optimizer

A pure Lean 4 (`Init`-only) formally verified matrix-chain associativity engine paired with an exact $O(N^3)$ Python DP optimizer and real NumPy execution benchmarks across Linear Attention, LoRA, MLA, and 6-matrix Transformer subgraphs.

## Architecture
- `proofs.lean`: Pure Lean 4 (`Init` only — **0 `import Mathlib`, 0 `sorry`, 0 custom `axiom`**) defining exact matrices `Mat m n := Fin m -> Fin n -> Int`, finite sum `finSum`, matrix product `matMul`, dimension-indexed AST `Chain : Nat -> Nat -> Type`, `evalChain`, `chainCost`, and cost-guided association passes (`assocRight`, `assocLeft`, `optAssocLocal`, `optAssocBottomUp`) across **17 formally verified theorems** (16 core + 1 helper).
- `sim.py`: Exact $O(N^3)$ matrix-chain DP optimizer (`dp_optimal_chain`) + real NumPy FP64 execution benchmarks measuring both exact FLOP collapse and real wall-clock speedups with `< 1e-12` parity.
- `verify.py`: Standalone verification suite exiting `0`.
- `test_matmul_chain_egraph.py`: 9 pytest unit & integration tests (including exhaustive Catalan brute-force check and exact int64 associativity).
- `graveyard.md`: 3 rejected naive association heuristics with exact quantitative failure thresholds.

## Lean 4 Theorem Inventory (17 Theorems — Pure `Init`)
| # | Theorem | Formal Guarantee |
|---|---------|------------------|
| H1 | `finSum_zero` | `finSum n (fun _ => 0) = 0` |
| 1 | `finSum_add` | Additivity of finite summation over `Fin n` |
| 2 | `finSum_mul_left` | Left scalar distributivity over `finSum` |
| 3 | `finSum_mul_right` | Right scalar distributivity over `finSum` |
| 4 | `finSum_comm` | Fubini swap of nested finite sums |
| 5 | `matMul_assoc` | Exact matrix associativity `(A * B) * C = A * (B * C)` |
| 6 | `assocRight_sound` | `evalChain (assocRight c) = evalChain c` |
| 7 | `assocLeft_sound` | `evalChain (assocLeft c) = evalChain c` |
| 8 | `optAssocLocal_sound` | Soundness of cost-guided local re-association |
| 9 | `optAssocLocal_cost_le` | `chainCost (optAssocLocal c) <= chainCost c` |
| 10 | `optAssocBottomUp_sound` | End-to-end semantic soundness of bottom-up optimizer |
| 11 | `optAssocBottomUp_cost_le` | End-to-end cost monotonicity of bottom-up optimizer |
| 12 | `linear_attention_flop_dominance` | Parametric `Q (K^T V) < (Q K^T) V` for all `0 < d < S` |
| 13 | `linear_attention_concrete_64x` | Exact `64x` MAC collapse at `S = 4096, d = 64` |
| 14 | `lora_forward_flop_dominance` | Parametric `(x B) A < x (B A)` for all `0 < B_tok, 0 < r, 2*r < d` |
| 15 | `mla_projection_flop_dominance` | Parametric `x (W_UQ W_UK^T) < (x W_UQ) W_UK^T` for all `0 < d_c < S, D` |
| 16 | `dp_min_split_dominates` | DP optimal-substructure monotonicity (`min c1 c2 <= c1, c2`) |

## Verified Transformer-Graph Benchmarks (`sim.py`, FP64)
| Workload | Baseline Tree | DP-Optimal Tree | FLOP Speedup | Wall Speedup | Max Abs Err (FP64) |
|---|---|---|---:|---:|---:|
| `linear_attention` (`2048,64,2048,64`) | `((Q @ KT) @ V)` | `(Q @ (KT @ V))` | **32.00x** | **10.22x** | `7.77e-16` |
| `lora_forward` (`1024,2048,16,2048`) | `(x @ (B @ A))` | `((x @ B) @ A)` | **65.00x** | **10.31x** | `1.80e-16` |
| `mla_projection` (`2048,128,2048,128`) | `((x @ W_UQ) @ W_UKT)` | `(x @ (W_UQ @ W_UKT))` | **16.00x** | **8.55x** | `5.00e-16` |
| `transformer_6mat_dp` (6-matrix chain) | Left-to-right eager | `((x @ ((W_uq @ W_ukT) @ (K_c @ V_c))) @ W_o)` | **18.10x** | **13.27x** | `5.83e-16` |

## Reproduction Commands
```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
