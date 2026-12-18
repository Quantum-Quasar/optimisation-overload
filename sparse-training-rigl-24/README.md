# `sparse-training-rigl-24`: 2:4 Semi-Structured vs. Unstructured RigL Training & Transposable Backward-Pass Bounds

- **Audit Section(s):** Sections 3, 4.5, 5.2
- **Verification Contract:** `python3 sparse-training-rigl-24/verify.py` (`PASS`, ~22.6s on CPU, including Lean 4 check)
- **Machine-Checked Proofs:** `/usr/bin/lean sparse-training-rigl-24/proofs.lean` (`PASS`, 0 `sorry`, 0 custom axioms, pure Lean 4 core)

---

## Problem Statement

Modern NVIDIA H100 and B200 Sparse Tensor Cores advertise `2.0x` peak FP16/BF16 throughput via 2:4 semi-structured sparsity (`50%` N:M). In end-to-end training, however, each linear layer $Y = X W^\top$ executes **three** equal-FLOP GEMMs: Forward (`Fprop`), Data-Gradient (`Dgrad`, using $W^\top$), and Weight-Gradient (`Wgrad`, dense activations $\times$ dense upstream gradients).

This lab quantifies the exact Amdahl 3-GEMM ceilings, proves why forward-only 2:4 and unstructured RigL (`50%–90%`) fail on H100/B200 Tensor Cores, exposes a **15.89% block deadlock bug** in naive greedy transposable 2:4 heuristics, and introduces two novel bidirectional sparse training algorithms: **`ExactT24-HystSTE`** and **`DD-T24`**.

---

## Headline Quantitative Results

### 1. 400-Step Attention + MLP BF16 Training & H100/B200 Roofline (`4096×4096×4096`)

| Regime | Val Loss (400 steps) | Mean Mask Flip Rate | Late Flip Rate | Dead Blocks | Valid T24 Steps | Ideal Amdahl Ceiling | H100-SXM5 Net Speedup | B200-SXM Net Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dense BF16 Baseline** | `0.02324` | `0.000%` | `0.000%` | `0` | `100%` | `1.000×` | `1.000×` | `1.000×` |
| **Fwd-Only 2:4 SR-STE** (Row-only) | `0.09697` | `4.013%` | `3.254%` | `0` | `0%` | `1.200×` ($6/5$) | `1.089×` | `1.091×` |
| **Naive Greedy T24 + Un-damped STE** | `0.14545` | `6.209%` | `4.664%` | `12,586` | `0%` | `1.500×` ($3/2$) | *Invalid mask* | *Invalid mask* |
| **Exact 90-Pattern T24 (Un-damped)** | `0.14271` | `7.263%` | `6.225%` | `0` | `100%` | `1.500×` ($3/2$) | `1.255×` | `1.260×` |
| **`ExactT24-HystSTE` (Novel 1)** | **`0.08445`** | **`0.105%`** | **`0.000%`** | **`0`** | **`100%`** | **`1.500×` ($3/2$)** | **`1.349×`** | **`1.350×`** |
| **`DD-T24` Curriculum (Novel 2)** | **`0.07668`** | **`0.025%`** | **`0.000%`** | **`0`** | **`100%`** | **`1.364×`** | **`1.261×`** | **`1.261×`** |
| **Unstructured RigL 50%** | `0.04453` | `0.594%` | `0.001%` | `0` | `0%` | `2.000×` | **`0.118×`** | **`0.104×`** |
| **Unstructured RigL 75%** | `0.13229` | `0.293%` | `0.000%` | `0` | `0%` | `4.000×` | **`0.232×`** | **`0.206×`** |
| **Unstructured RigL 90%** | `0.26843` | `0.113%` | `0.000%` | `0` | `0%` | `10.000×` | **`0.553×`** | **`0.494×`** |

- **RigL hardware break-even crossover:** $s^* = \mathbf{94.83\%}$ on H100-SXM5 and $s^* = \mathbf{95.42\%}$ on B200-SXM (well past accuracy collapse).
- **`ExactT24-HystSTE`** cuts mask flip thrashing by **68.9×** vs. un-damped Exact T24, lowers val loss by **40.8%** vs. un-damped Exact T24 and **12.9%** vs. forward-only Row-2:4 SR-STE, and amortizes bidirectional 2:4 repacking to reach **1.349× H100 / 1.350× B200** net speedup.

### 2. Projection Quality & Bit-Exact 2:4 Metadata Packing

- **Exact 90-Pattern Lookup (`masks.py`):** Enumerates all **90** doubly-2-regular $4\times 4$ binary masks (`TRANSPOSABLE_24_PATTERNS_U8`), scoring all $B$ blocks in one BLAS GEMM `(B, 16) @ (16, 90)` in $O(1)$ per block. Every cell appears in **45/90** patterns, guaranteeing $\ge 50.0\%$ worst-case Frobenius retention.
- **Gaussian $256\times 256$ retention:** Row-2:4 = `86.64%`, Exact T24 = `82.03%` (`0%` deadlocks), Greedy T24 = `81.72%` (**`15.89%` deadlocked blocks** with `<8` nonzeros).
- **Valid-greedy suboptimality counterexample:** Exact T24 retains `76.63%` vs. Greedy T24 `64.84%` (**+11.79 pp**).
- **FP16 2:4 pack/unpack parity:** `0` bit mismatches, exact `9/16 = 0.5625×` dense memory, exact `9/8 = 1.125×` metadata overhead factor over bare nonzero values.

---

## Files

- `masks.py`: Exact row-2:4, bit-exact FP16 metadata pack/unpack, 90-pattern exact transposable 2:4, EMA-hysteresis T24, vectorized greedy T24, and RigL prune/regrow.
- `roofline.py`: H100-SXM5 & B200-SXM 3-GEMM Amdahl and Sparse Tensor Core / CSR SpMM roofline model.
- `trainers.py`: Pure-NumPy BF16-simulated Self-Attention + GELU-MLP training harness across all 9 regimes.
- `benchmarks.py`: Full benchmark suite generating `benchmark_results.json`.
- `PROOFS.md`: Closed-form proofs of all 5 theorems and novel algorithm derivations.
- `proofs.lean`: 10 machine-checked Lean 4 theorems (pure `Init`, 0 `sorry`, 0 custom axioms).
- `verify.py` & `claim.json`: Deterministic verification contract (`<25s`).
- `tests/test_sparse_training.py`: 9 unit, parity, and finite-difference gradient tests.

---

## Reproduction Commands

```bash
python3 sparse-training-rigl-24/verify.py
pytest sparse-training-rigl-24/tests
/usr/bin/lean sparse-training-rigl-24/proofs.lean
```
