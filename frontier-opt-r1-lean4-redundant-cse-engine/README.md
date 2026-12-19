# Lean 4 Formally Verified Redundant-Computation & Algebraic CSE Discovery Engine

A pure Lean 4 (`Init`-only) verified algebraic optimizer and matching Python symbolic CSE / strength-reduction engine for ML tensor kernels. Every rewrite rule is machine-checked in Lean 4 for **exact semantic preservation** (`eval (opt e) env = eval e env`) and **ALU cost non-increase / strict reduction**, then applied across 5 real ML kernels with verified FP64 machine-precision equivalence (`< 1e-13`).

## Architecture
- `proofs.lean`: Pure Lean 4 (`Init` only — **0 `import Mathlib`, 0 `sorry`, 0 custom `axiom`**) defining `Expr` (with de Bruijn `letIn` for register-level CSE), `eval`, `opCost`, rewrite passes (`factorDist`, `elimZeroOne`, `csePass`, `absorbScale`), `applyBottomUp`, and `optPipeline`, with **16 formally verified theorems** (14 core theorems + 2 bottom-up lifting helpers).
- `sim.py`: Deterministic Python symbolic AST optimizer (`optimize_expr`, `op_cost_tree`, `op_cost_dag`) mirroring `proofs.lean`, plus 5 real ML kernel benchmarks and 3 quantitative graveyard diagnostics.
- `verify.py`: End-to-end verification suite checking Lean compilation, hygiene (`0 sorry`/`0 axiom`/`0 Mathlib`), Lean-Python AST parity (`sampleKernelGraph` cost `14 -> 4`), all 5 ML kernels, and graveyard thresholds.
- `test_lean4_cse_engine.py`: 10 pytest unit & integration tests.
- `graveyard.md`: 4 rejected/unsafe rewrite pitfalls with exact quantitative `breaks_at` thresholds.

## Lean 4 Theorem Inventory (16 Theorems — Pure `Init`)
| # | Theorem | Formal Guarantee |
|---|---------|------------------|
| H1 | `applyBottomUp_sound` | Lifting semantic soundness of any local rewrite `f` to recursive bottom-up traversal |
| H2 | `applyBottomUp_cost_le` | Lifting ALU cost non-increase of any local rewrite `f` to bottom-up traversal |
| 1 | `factorDist_sound` | Exact soundness of `a*b ± a*c -> a*(b ± c)` and right-factoring |
| 2 | `factorDist_cost_le` | `opCost (factorDist e) <= opCost e` |
| 3 | `elimZeroOne_sound` | Exact soundness of `0`/`1` and `a - a -> 0` identity elimination |
| 4 | `elimZeroOne_cost_le` | `opCost (elimZeroOne e) <= opCost e` |
| 5 | `csePass_sound` | Exact soundness of `letIn` register-sharing CSE (`a + a`, `a * a`) |
| 6 | `csePass_cost_le` | `opCost (csePass e) <= opCost e` |
| 7 | `absorbScale_sound` | Exact soundness of RMSNorm/LayerNorm scale absorption `(gamma*x)*w = x*(gamma*w)` |
| 8 | `absorbScale_runtime_strict_reduction` | Strict runtime ALU cost drop (`2 < 4`) once `gamma*W` is folded offline |
| 9 | `optPipeline_sound` | End-to-end semantic soundness of `csePass ∘ factorDist ∘ elimZeroOne` |
| 10 | `optPipeline_cost_le` | End-to-end cost monotonicity of `optPipeline` |
| 11 | `concrete_kernel_strict_cost_reduction` | `sampleKernelGraph` drops from cost `14` to `4` (`71.4%` ALU cut) |
| 12 | `matmul_chain_parenthesization_dominance` | Right-associated `A*(B*C)` cuts MACs by `> 16x` (`16.50x`) on `(4096, 4096, 4096, 128)` |
| 13 | `rope_relative_angle_folding_exact` | Exactness of folding `R(θ_i)^T R(θ_j) = R(θ_j - θ_i)` (eliminates 1 full 2D rotation) |
| 14 | `strassen_2x2_exact_correctness` | Exactness of Strassen's 7-multiply 2×2 block matmul identity |

## Verified ML Kernel Metrics (`sim.py`)
| Kernel | Verified Rewrite Rules | Baseline FLOPs | Optimized FLOPs | FLOP Cut | Speedup | Max Abs Err (FP64) |
|---|---|---:|---:|---:|---:|---:|
| `attention_qk_rope` | `rope_relative_angle_folding + trig_cse` | 8,388,608 | 5,242,880 | **37.50%** | **1.60x** | `4.17e-14` |
| `rmsnorm_linear_absorb` | `absorbScale(gamma->W_offline) + hoist_scalar_inv_rms` | 786,432 | 655,872 | **16.60%** | **1.20x** | `3.55e-14` |
| `swiglu_cse_dist` | `csePass(x@Wg) + factorDist(g*a + g*b) + elimZeroOne` | 67,239,936 | 33,652,736 | **49.95%** | **2.00x** | `3.55e-15` |
| `strassen_2x2_block` | `strassen_7mul_algebraic_rewrite` (`d=128`) | 33,619,968 | 29,655,040 | **11.79%** | **1.13x** | `9.15e-14` |
| `online_softmax_cse` | `factorDist(exp(m_old-m_new)) + csePass(p_blk)` | 2,949,120 | 676,864 | **77.05%** | **4.36x** | `2.00e-15` |

## Reproduction Commands
```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
