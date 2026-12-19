# Lean 4 Formal Error-Bound Certificates for Quantized Integer Dot Products (`formal-lean4-quant-dot-error`)

## Problem Statement
Low-bit integer GEMM/dot-product kernels (INT8/INT4) face three silent correctness hazards: (1) accumulator bit-width wraparound (INT16 overflow), (2) severe quantization scale inflation from $\pm 12\sigma$ activation outliers, and (3) unsound heuristic $\sqrt{n}$ error bounds that break under sign-aligned rounding. This lab formalizes inductive $n$-element bilinear dot-product error certificates and INT16/INT32 overflow bounds in **pure Lean 4.36.0 core (`Init` only, 12 theorems)**.

## Headline Results ($n = 512$)
| Workload | Alg1 `BlockScaled-Cert` (Cert / Err / Sound) | Alg2 `OutlierSplit-Cert` (Cert / Sound) | D2 `Global-PerTensor` (Cert) | D1 `INT16-Accum` | D3 `SqrtN-Heuristic` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Gaussian ($n=512$)** | 8.33 / 0.24 / **Yes** | **7.22** / **Yes** | 12.30 | Safe | Sound |
| **HeavyTail $\pm 12\sigma$ Outliers** | **11.56** (2.17x tighter) / 0.66 / **Yes** | **6.78** (**3.70x tighter**) / **Yes** | 25.12 | Safe | Sound |
| **Adversarial Sign-Aligned** | 41,483.98 / 2,983.14 / **Yes** | **40,145.80** / **Yes** | 51,600.28 | **OVERFLOW (err 5.16M)** | **UNSOUND (21.6x viol)** |

## Reproduction
```bash
/usr/bin/lean formal-lean4-quant-dot-error/proofs.lean
python3 formal-lean4-quant-dot-error/verify.py
pytest -q formal-lean4-quant-dot-error/
```
