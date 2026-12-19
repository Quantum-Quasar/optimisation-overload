# `formal-smt-tensor-shape-verifier`

**Automated Symbolic Tensor-Shape, Broadcast, and Memory-Aliasing Verification over Dynamic Computational Graphs**

## Problem Statement
Dynamic ML computation graphs (symbolic batch $B$, sequence length $S$, heads $H$, hidden dim $D = 64H$) suffer from subtle shape/broadcast bugs that pass concrete trace-time fuzzing (`B=1, S=16, H=8`) yet crash or silently corrupt outputs at runtime, and from in-place memory-aliasing hazards (expanded zero-stride views, overlapping positive-stride sliding windows, and overlapping slices) that coarse storage-ID checks either over-block or miss.

## Pathways & Headline Quantitative Results (10 Dynamic Graphs + 8 In-Place Aliasing Cases)

| Pathway | Verdict | Bugs / Hazards Caught | False Negatives | False Positives | Key Advantage / Failure Mode |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Algo 1: `Interval-Affine-SMT-ShapeVerifier`** | `[PROMISING]` | **`5 / 5`** (`100.0%` recall) | **`0`** | **`0`** | Proves universal dynamic safety or synthesizes verified concrete counterexample |
| **Algo 2: `Strided-Polyhedral-AliasVerifier`** | `[PROMISING]` | **`4 / 4`** hazards + **`4 / 4`** safe proved | **`0`** | **`0`** | Exact interval + GCD/Bézout lattice disjointness & hierarchical injectivity |
| **F1: `Concrete-Sample-Fuzzing-Only`** | `[NOT PROMISING]` | `0 / 5` (`0.0%` recall) | **`5`** | `0` | Fooled by accidental `B=1` broadcast, `S=16` divisibility, and `H=8` coincidence |
| **F2: `StorageID-Only-AliasCheck`** | `[NOT PROMISING]` | `3 / 4` hazards | `1` | **`4`** (`100%` FP on safe splits) | Falsely blocks every disjoint split/chunk/even-odd view, forcing copies |
| **F3: `Naive-ZeroStride-Only-Check`** | `[NOT PROMISING]` | `1 / 4` hazards | **`3`** (`75%` missed) | `0` | Misses overlapping positive-stride sliding windows and overlapping slices |

## Reproduction
```bash
/usr/bin/lean formal-smt-tensor-shape-verifier/proofs.lean
python3 formal-smt-tensor-shape-verifier/verify.py
pytest -q formal-smt-tensor-shape-verifier/
```
