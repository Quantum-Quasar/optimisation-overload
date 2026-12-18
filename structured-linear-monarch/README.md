# `structured-linear-monarch/` — Structured Fast Linear Operators & Winograd Roofline Lab

Mathematical implementation, exact algebraic parity verification, expressivity/projection analysis, and NVIDIA H100-SXM5 / B200-SXM Tensor Core roofline modeling for structured linear operators (Audit **Section 5.1**).

## Quick Reproduction

```bash
cd structured-linear-monarch
python3 verify.py
```

Runs `benchmarks.py` (regenerating `benchmark_results.json`), `pytest -q tests` (9 deterministic tests), and cross-checks all metrics in `claim.json` in `< 2s`.

## Implemented Operators (`operators.py`)

| Operator | Structure | FLOPs (batch $B$) | Params | Exact FP64 Parity |
| :--- | :--- | :--- | :--- | :--- |
| `DenseLinear` | $Y = X W^T$ | $2 B N^2$ | $N^2$ | Baseline |
| `MonarchLinear` | $M = P L P^T R$, $N = p \cdot q$ | $2 B N (p + q)$ ($4 B N^{3/2}$ for $p=q=\sqrt{N}$) | $N(p + q)$ | $\le 6.22 \times 10^{-15}$ |
| `project_to_monarch` | Exact Block-SVD over $N$ rank-1 $p \times q$ submatrices | $O(N p q \min(p,q))$ offline | $N(p + q)$ | $\le 4.32 \times 10^{-16}$ (on Monarch) |
| `ButterflyLinear` / `KaleidoscopeLinear` | $\log_2 N$ (or $2 \log_2 N$) stages of $N/2$ $2\times 2$ blocks | $4 B N \log_2 N$ | $2 N \log_2 N$ | $\le 7.11 \times 10^{-15}$ |
| `KroneckerLinear` + `project_to_kronecker` | $A \otimes B$ + exact Van Loan SVD | $2 B N (p + q)$ | $p^2 + q^2$ | $\le 2.66 \times 10^{-15}$ |
| `Winograd2D` | $F(m\times m, 3\times 3)$, $m \in \{2, 4, 6\}$ | $\frac{(m+2)^2}{9 m^2}\times$ direct muls | Fixed transforms | $\le 4.22 \times 10^{-14}$ (optimal pts) |

## Key Findings

### 1. Closed-Form Wall-Clock Crossover $N^*$ (`roofline.py`)
In BF16 ($s=2$ bytes) for square Monarch ($p = q = \sqrt{N}$), asymptotic large-batch arithmetic intensity is $\text{AI}_{\text{unfused}} = \sqrt{N}/2$ FLOP/byte (`4 B N s` HBM activation traffic) vs. $\text{AI}_{\text{fused}} = \sqrt{N}$ FLOP/byte (`2 B N s` HBM activation traffic). Equating HBM-bound Monarch time to compute-bound Dense GEMM time gives the exact asymptotic crossover:
$$N^*_{\infty} = \frac{c_{\text{act}} \cdot s}{2} \cdot \eta_{\text{dense}} \cdot \text{AI}_{\text{ridge}}$$
where $c_{\text{act}} = 2$ (SRAM-fused), $4$ (unfused 2-stage with epilogue transpose), or $8$ (naive unfused with explicit transpose kernels):
- **H100-SXM5** ($\text{AI}_{\text{ridge}} = 295.2$ FLOP/B): $N^*_\infty = 501.9$ (SRAM-fused), $1003.8$ (unfused), $2007.5$ (naive).
- **Finite-batch decode ($B = 1$)**: Kernel launch latency ($2 \times 4\,\mu\text{s}$ vs. $4\,\mu\text{s}$) pushes **unfused Monarch crossover** to $N^* = 2688$ on H100 and **$N^* = 3840$ on B200** (higher HBM3e bandwidth finishes dense weight loads faster, amplifying launch-overhead penalty).
- **Large-batch ($B = 1024$) H100 speedups**: SRAM-fused Monarch reaches **$4.81\times$** at $N=4096$ and **$24.80\times$** at $N=16384$ (vs. $2.45\times$ and $13.01\times$ unfused, while naive unfused loses at $N \le 2048$).

### 2. Documented Dead Ends
- **Butterfly $O(N \log N)$ on Tensor Cores**: $2\times 2$ blocks fall back to SIMT cores and incur $\log_2 N$ HBM round-trips; unfused Butterfly is **slower than Dense GEMM** up to $N = 8192$ ($0.92\times$ H100, $0.75\times$ B200 at $B=1024$) despite $>300\times$ fewer FLOPs.
- **Post-hoc Monarch/Kronecker Factorization of Dense Weights**: Exact Block-SVD on a dense Gaussian $256 \times 256$ matrix leaves $88.65\%$ relative Frobenius error (Monarch) and $99.21\%$ (Kronecker), proving structured operators must be trained from scratch or distilled.
- **Winograd $F(6\times 6, 3\times 3)$ in FP16/BF16**: 2D Vandermonde condition number explodes from $52.0$ ($F(2\times 2)$) $\to 2.29 \times 10^8$ ($F(4\times 4)$) $\to 7.76 \times 10^{11}$ ($F(6\times 6)$ optimal points, $5.19\%$ BF16 error) and $4.23 \times 10^{17}$ ($F(6\times 6)$ integer Cook-Toom points: $40.6\%$ FP16 error, $354.9\%$ BF16 error).
- **Low-Rank / Kronecker on High-Rank Residuals & Orthogonal Maps**: Rank-16 low-rank projection fails on $I_{256}$ ($96.82\%$ error); Kronecker fails on random orthogonal $Q \in O(256)$ ($99.24\%$ error).

## Files
- `operators.py` — Dense, Monarch (+ exact Block-SVD solver), Butterfly, Kaleidoscope, Kronecker (+ Van Loan solver), Low-Rank, and Winograd 2D ($F(2\times 2/4\times 4/6\times 6, 3\times 3)$) implementations.
- `roofline.py` — H100-SXM5 and B200-SXM Tensor Core roofline models and closed-form/numerical crossover $N^*$ solvers.
- `benchmarks.py` — Runs all 4 suites and writes `benchmark_results.json`.
- `tests/test_structured_linear.py` — 9 deterministic pytest checks.
- `verify.py` — Full end-to-end verification harness.
- `claim.json` — Machine-readable verification contract.
