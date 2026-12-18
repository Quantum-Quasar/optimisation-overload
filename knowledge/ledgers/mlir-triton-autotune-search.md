# Ledger: Surrogate-Guided MLIR/Triton Tile & Warp-Schedule Autotuning
- **Directory:** `mlir-triton-autotune-search/`
- **Audit Section(s):** `Sec 5.3 / Wave 19 (Compiler & Codegen Frontiers)`
- **Verification Contract:** `python3 mlir-triton-autotune-search/verify.py` (`PASS`)
- **Last Updated:** Wave 19 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`HardwareCliff-ParetoPruner` (2-Level Factored Hierarchical Pruner)** | `[PROMISING]` | Prunes `98.31%--99.54%` (mean `99.04%`) of `70,000` schedules to `324--1,186` frontier candidates; retains `12/12` (`100%`) exact global oracles (`O(N/20)` factored base scan) | Yes (zero false-negative cliff drops; certified upper-bound filter; 8 Lean 4.36.0 theorems) | Breaks only if an unmodeled silicon pathology violates the residual envelope `[0.85, 1.15]` |
| **`FeasibleRoofline-BO` (Physics-Informed Residual Matérn-5/2 GP-BO)** | `[PROMISING]` | Reaches `98.74%--100.00%` (mean `99.90%`) of true `70,000`-config oracle peak TFLOPS in `14` (`<15`) evals with `0.0%` invalid/cliff trials (`5,000x` fewer evals than exhaustive grid) | Deterministic (`0` bitwise discrepancies across runs); `<=1.26%` worst-case gap to exhaustive oracle | Requires smooth microarchitectural residual in log-schedule space + accurate analytical prior `mu_0` |
| **D1: Unconstrained Random / Black-Box GP-BO (15 evals)** | `[NOT PROMISING]` | Raw space is `73.1%` invalid/cliff; Random(15) wastes `69.4%` trials (`46.53%` mean oracle); Black-Box BO(15) wastes `58.3%` (`28.49%` mean oracle; `100%` invalid / `0.0%` oracle on 3/4 FA3 workloads) | N/A (stochastic; fixed seeds) | Sharp discontinuous SMEM/RF/TMEM/WGMMA cliffs destroy smooth black-box GP acquisition |
| **D2: Pure Analytical FLOPs-Only Ranking** | `[NOT PROMISING]` | Mean `68.97%` oracle TFLOPS; collapses to `16.80%` on B200 skinny decode (`16x8192`), `23.8%` on H100 skinny decode (`32x8192`), and `41.9%` on B200 FA3 decode-adjacent | Deterministic | Ignores wave-quantization tail cliffs (`T_cta = C_gpu + 1` -> ~50% drop), L2 swizzle thrashing, and ragged MoE padding |
| **D3: Static Single-Tile Default `(128,128,64,8,3,1,1)`** | `[NOT PROMISING]` | Mean `54.55%` oracle; loses `2.60x--3.52x` on skinny decode GEMM, `1.34x--1.51x` on ragged MoE, and crashes with `228 KB` SMEM overflow (`0.0 TFLOPS`) on `2/12` workloads (both FP16 FA3) | Deterministic | No single static tile fits all aspect ratios, ragged expert histograms, and FP16/FP8 SMEM budgets |
| **D4: Exhaustive Grid Search Across Dynamic Shapes** | `[NOT PROMISING]` | `70,000 x 100 = 7,000,000` trials (`29.17 GPU-h` at `15 ms/trial`) vs `1,400` trials (`21.0 s`) for `FeasibleRoofline-BO` (`5,000x` combinatorial blowup) | Exact oracle | Impractical for dynamic LLM/MoE serving with dozens to hundreds of `(seq_len, batch, expert_bucket)` shapes |

## Reusable Verified Primitives (For Other Problems)
- **`FactoredHardwareCliffPruner`** (`mlir-triton-autotune-search/algorithms.py:hardware_cliff_pareto_pruner`, `proofs.lean:smem_cliff_pruning_sound`, `register_cliff_and_hopper168_sound`, `wgmma_warp_group_pruning_sound`): Exploits Cartesian factorization `(BM, BN, BK, warps, stages) x (swizzle, split_k)` to prune `>98%` of GPU schedules in `O(N/20)` before expanding scheduling axes, with zero false negatives on valid schedules.
- **`CertifiedRooflineUpperBoundFilter`** (`mlir-triton-autotune-search/algorithms.py`, `proofs.lean:upper_bound_filter_preserves_oracle`, `pareto_dominance_elimination_complete`): Given any analytical prior `mu_0(c)` with residual envelope `[alpha, beta]`, retains `{c : beta * mu_0(c) >= alpha * max_a mu_0(a)}`, guaranteeing exact global oracle retention.
- **`ResidualPhysicsGP`** (`mlir-triton-autotune-search/algorithms.py:run_feasible_roofline_bo`): Models normalized multiplicative silicon residual `r(c) = (y(c) - mu_0(c)) / mu_0(c)` via Matérn-5/2 GP with Expected Improvement in TFLOPS space, converging to `>=98.7%` oracle in `<=14` hardware measurements.
- **`WaveQuantizationTailBound`** (`mlir-triton-autotune-search/proofs.lean:wave_quantization_tail_bound`): Machine-checked sandwich bound `T_cta <= W * C_gpu < T_cta + C_gpu` and exact 1-CTA overflow cliff (`T_cta = C_gpu + 1` -> `W = 2`, wasting `C_gpu - 1` SM slots).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Unconstrained Random Search or naive Black-Box GP-BO directly over the raw 7-D MLIR/Triton schedule space `(BM, BN, BK, warps, stages, swizzle, split_k)`.
  - **`breaks_at`:** `73.1%` of the 70,000-config space violates hard SMEM (`>228 KB`), RF (`>65,536/SM` or `>255/thread`), Hopper `168`-reg warp-group, Blackwell `512`-col TMEM, or `4`-warp WGMMA/UMMA cliffs; naive BO wastes `58.3%--100%` of trials on `0.0 TFLOPS` cliffs (averaging `28.49%` oracle at 15 evals).
  - **`salvage`:** Matérn-5/2 GP-BO + Expected Improvement is highly sample-efficient (`>=98.7%` oracle in 14 evals) once restricted to the `HardwareCliff-ParetoPruner` feasible frontier and paired with a physics prior mean.
  - **`closeness`:** Works only on pre-pruned, hand-curated spaces of `<50` guaranteed-valid configs.

- **`kind`:** `false_step`
  - **`strategy`:** Pure analytical FLOPs-only tile ranking (`min(peak_tc * tile_eff, tile_AI * hbm_bw)`) selecting Top-1 without modeling wave quantization, L2 swizzle working sets, or ragged MoE padding.
  - **`breaks_at`:** Misses 2-wave tail-effect cliffs (`T_cta = C_gpu + 1` -> ~50% drop) and small-grid under-utilization (`T_out < N_SM`), collapsing to `16.80%` oracle on B200 skinny decode (`16x8192`) and `23.8%` on H100 skinny decode (`32x8192`), averaging `68.97%` overall.
  - **`salvage`:** Analytical roofline terms (`tc_tile_eff`, `stage_eff`, `tile_AI`) remain essential building blocks inside the full physics prior `mu_0(c)` once augmented with `wave_eff`, `l2_hit`, `padding_eff`, and `splitk_overhead`.
  - **`closeness`:** Achieves `88%--92%` oracle only on large, compute-bound square/prefill GEMMs where `T_out >> N_SM` and L2 swizzle is secondary.

- **`kind`:** `regime_inversion`
  - **`strategy`:** Static single-tile Triton/CUTLASS default `(BM=128, BN=128, BK=64, warps=8, stages=3, swizzle=1, split_k=1)` across all shapes and kernel families.
  - **`breaks_at`:** Loses `2.60x` (H100 `32x8192`) to `3.52x` (B200 `16x8192`) on skinny decode GEMMs (low SM utilization + wasted M-padding), loses `1.34x--1.51x` on Zipfian ragged MoE, and crashes with `228 KB` SMEM overflow (`0.0 TFLOPS`) on FP16 FA3 (`2/12` workloads).
  - **`salvage`:** Remains a reasonable cold-start sanity check for large FP16/FP8 square GEMMs (`72.6%--86.8%` oracle).
  - **`closeness`:** Only competitive on static-shape square GEMM or FP8 FA3 prefill where `M, N >= 2048` and `smem <= 228 KB`.

- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Exhaustive grid search over all `70,000` schedules per dynamic serving shape.
  - **`breaks_at`:** Across `100` dynamic serving shapes, requires `7,000,000` compile+benchmark evaluations (`29.17 GPU-hours` at `15 ms/trial`), exceeding deployment/CI budgets by `5,000x` compared to `FeasibleRoofline-BO` (`1,400` evals / `21.0 s`).
  - **`salvage`:** Exhaustive evaluation on a small offline calibration set can validate the residual envelope `[alpha, beta]` for `HardwareCliff-ParetoPruner`.
  - **`closeness`:** Only viable for a single fixed training GEMM shape amortized over multi-day training runs.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `FeasibleRoofline-BO` with cross-shape transfer learning (multi-task GP sharing residual embeddings across neighboring `(M, N, K)` buckets to cut cold-start budget from 14 to `<6` evals).
- [ ] Validate `HardwareCliff-ParetoPruner` directly inside Triton / MLIR-Linalg `triton.autotune` hooks on live H100/B200 silicon.
- [ ] Couple `FeasibleRoofline-BO` with `blackwell-tmem-megakernel`'s `SpillFree-PartitionDP` for joint fusion-boundary + tile-schedule co-search.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 5.3:** `[Empirical Note — Promising]` `HardwareCliff-ParetoPruner` + `FeasibleRoofline-BO` (`mlir-triton-autotune-search/`) prunes `99.04%` of a `70,000`-config MLIR/Triton schedule space (retaining `12/12` exact oracles) and reaches `99.90%` mean (`98.74%` min) oracle TFLOPS in `14` evaluations (`0.0%` cliff failures, `5,000x` cheaper than exhaustive grid across 100 dynamic shapes), backed by 8 machine-checked pure Lean 4.36.0 core theorems.
- **Section 5.3:** `[Empirical Note — Not Promising / Falsified]` Unconstrained Black-Box BO (`58.3%` cliff failures, `28.49%` mean oracle), FLOPs-only analytical ranking (`16.8%` worst-case on skinny decode), static `(128,128,64)` defaults (`2.60x--3.52x` skinny decode loss + `2/12` FP16 FA3 SMEM crashes), and exhaustive dynamic-shape grid search (`29.17 GPU-h` for 100 shapes) are all empirically falsified.
