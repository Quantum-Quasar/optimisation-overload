# Graveyard of Failed & Suboptimal Activation Approximations

This document records three classic numerical failure modes that motivate **Remez Equioscillating Minimax Polynomials**, **Even/Odd Symmetry FMA Halving**, and **$2^k$ Range Reduction** in NPU/SIMD activation kernels.

## 1. Taylor Polynomial Boundary Blowup (Runge-Like Tail Error)

- **Failure mechanism**: Maclaurin/Taylor expansions concentrate all $n+1$ derivatives at a single point ($x = 0$), minimizing error near the origin at the cost of catastrophic $O(|x|^{n+1})$ error explosion near the interval endpoints. Even for entire functions like $\text{erf}(x)$ and $\text{GELU}(x) - x/2$, the alternating Taylor series suffers massive cancellation and tail divergence for $|x| \ge 3$.
- **Measured blowup (`sim.py`)**:
  - `exp(r)` on $[-\ln(2)/2, \ln(2)/2]$ at degree 5: Taylor max error is **$2.531 \times 10^{-6}$**, which is **$33.5\times$ worse** than the equal-degree Remez minimax polynomial (**$7.558 \times 10^{-8}$**).
  - Odd degree-13 `erf(x)` on $[-3, 3]$: Taylor max error explodes to **104.49** (and `erf(x)/x` error is **34.83** vs **$3.052 \times 10^{-4}$** for Remez — a **$114{,}115\times$** gap).
  - Even degree-20 `GELU(x)` on $[-5, 5]$: Taylor max error explodes to **$5{,}851$** vs **$2.707 \times 10^{-5}$** for Remez (**$2.16 \times 10^8\times$** gap).

## 2. Naive Equispaced Lagrange Interpolation Oscillation (Runge Phenomenon)

- **Failure mechanism**: Fitting a degree-$n$ polynomial through $n+1$ equally spaced nodes on $[-5, 5]$ causes the Lebesgue constant $\Lambda_n$ to grow exponentially as $O(2^n / (n \log n))$. Even for smooth activations like $\text{GELU}(x) - x/2$, the interpolant oscillates wildly near the interval edges.
- **Measured oscillation (`sim.py`)**:
  - Degree-16 equispaced Lagrange interpolation of $\text{GELU}(x) - x/2$ on $[-5, 5]$ suffers **$L_\infty$ max error = $0.1077$** — over **$200{,}000\times$ worse** than the 2-segment even-symmetric Remez fit (**$4.919 \times 10^{-7}$**).
- **Remez fix**: Initializing at Chebyshev-Lobatto nodes and iteratively exchanging extrema via the $(n+2)\times(n+2)$ equioscillation linear system levels all $n+2$ error peaks to exact uniform magnitude (`equiosc_ratio < 1.00001`).

## 3. Un-Reduced `exp(x)` Requiring Degree $> 40$ Without $2^k$ Range Reduction

- **Failure mechanism**: Approximating $\exp(x)$ directly across $[-20, 20]$ without range reduction forces the polynomial to track an $e^{40} \approx 2.35 \times 10^{17}$ dynamic range, causing the monomial remainder $|x|^{d+1}/(d+1)!$ to remain huge until $d \gg e \cdot |x|$.
- **Measured degree explosion (`sim.py`)**:
  - To reach $< 10^{-6}$ relative error at $x = 10$, un-reduced Taylor needs **degree 28**.
  - At $x = 20$, un-reduced Taylor needs **degree 45** ($> 40$ FMAs, plus severe float32 overflow/cancellation).
- **Range-reduction fix**: Writing $x = k \ln 2 + r$ with $k = \text{round}(x / \ln 2)$ and $|r| \le \ln(2)/2 \approx 0.3466$ shrinks the interval by $57.7\times$ relative to $[-20, 20]$ (`range_reduction_monomial_contraction` in `proofs.lean`), achieving **$1.067 \times 10^{-7}$** relative error across $[-20, 20]$ with only **degree 5 (5 FMAs)** + `ldexp` bit-exponent shift!
