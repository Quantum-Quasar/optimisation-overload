# Lean 4 Formal Verification of Roofline & Communication-Bound Laws (`formal-lean4-roofline-bounds`)

## Problem Statement
Performance modeling for distributed LLM kernels relies on the 2-roof (Compute/HBM) and 3-roof (Compute/HBM/Interconnect) roofline bounds, yet ad-hoc estimators routinely violate physical lower bounds, overestimate overlapped schedules by up to 3x, or misclassify near-ridge kernels due to single-precision rounding. This lab formalizes the core roofline, ridge-point, overlap-ceiling, and communication-hiding laws in **pure Lean 4.36.0 core (`Init` only, 12 theorems)** and pairs them with an exact integer/rational kernel certifier.

## Headline Results (H100 SXM: 1000 TFLOP/s, 3.35 TB/s HBM3, 450 GB/s NVLink4)
| Kernel | Exact Bottleneck | 3-Roof Opt `T_opt` | Overlap Speedup (`T_ser / T_opt`) | D1 Compute-Only Error | Float32 D3 Match? |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Decode GEMV Batch-1 (70B)** | `MEMORY` | 41,791.04 us | 1.00x | **298.51x under** | Yes |
| **Prefill GEMM 4K Tokens** | `COMPUTE` | 560,000.00 us | 1.15x | 1.00x | Yes |
| **TP8 Comm-Bound Small Batch** | `COMM` | 80,000.00 us | 1.40x | **4.00x under** | Yes |
| **Balanced 3-Roof Overlapped** | `COMPUTE` | 1,000.00 us | **3.00x** (D2 3x over) | 1.00x | Yes |
| **Adversarial Near-Ridge Boundary** | `MEMORY` | 1,000.00 us | 2.00x | 1.00x | **No (Misclassified)** |

## Reproduction
```bash
/usr/bin/lean formal-lean4-roofline-bounds/proofs.lean
python3 formal-lean4-roofline-bounds/verify.py
pytest -q formal-lean4-roofline-bounds/
```
