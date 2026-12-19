# Graveyard of Failed & Rejected Symmetric Eigensolver Designs (`Implicit Francis QR`)

Each rejected design below was quantitatively evaluated in `sim.py` and formally bounded in `proofs.lean`.

## 1. Naive Explicit Unshifted Dense QR (`naive_unshifted_dense_qr`)
- **Failure Mode:** Forms dense `Q, R = qr(A); A = R @ Q` at $O(N^3)$ FLOPs per sweep with only slow linear convergence (`|lambda_i / lambda_j|^k`), failing to converge even after 400 sweeps at `N = 256`.
- **Exact Quantitative Breakpoint (`breaks_at`):** Breaks for all `N >= 3` (`6 * N < N^3`, Theorem `implicit_bulge_chase_sweep_beats_dense_qr`).
- **Measured Failure Metrics (`N = 256`):** Requires **`> 26,000x` more FLOPs** and **`> 50x` longer wall-clock time** than Implicit Francis Givens Bulge-Chasing while still failing to reach `< 1e-11` accuracy!

## 2. Explicit Shifted Dense QR (`explicit_shifted_dense_qr`)
- **Failure Mode:** Even with Wilkinson's cubic shift and trailing deflation, explicitly running dense `np.linalg.qr(sub - mu * I)` destroys tridiagonal sparsity and pays $O(N^3)$ FLOPs per sweep ($O(N^4)$ total).
- **Exact Quantitative Breakpoint (`breaks_at`):** Breaks for all `N >= 32` (`86x` FLOP overhead at `N=32`, **`4,921x` FLOP overhead at `N = 256`** vs Implicit Francis bulge-chasing).

## 3. Rayleigh-Quotient Shift (`mu = d_m`) on Symmetric Tridiagonals
- **Failure Mode:** Stalls indefinitely on symmetric matrices with equal diagonal entries and non-zero off-diagonals — most famously Wilkinson's `[[0, 1], [1, 0]]`, where `mu = 0` leaves `T - mu I = T` completely unchanged so `Q = [[0, 1], [1, 0]]` and `R Q = T` repeats forever!
- **Exact Quantitative Breakpoint (`breaks_at`):** Breaks immediately on `[[0, 1], [1, 0]]` (`err = 1.00` after 50 sweeps vs Wilkinson shift converging in **1 sweep** to `err < 1e-15`, Theorem `wilkinson_counterexample_shift_root`).

## 4. Naive Quadratic-Formula Wilkinson Shift (Catastrophic Cancellation)
- **Failure Mode:** Computing `mu = 0.5*(a + d) ± sqrt(((a - d)/2)^2 + b^2)` directly suffers catastrophic cancellation when `|b| << |a - d|` (near convergence), losing precision in `mu` and degrading cubic convergence to linear.
- **Why Rationalized Wilkinson Shift Wins:** Using `mu = d - sign(delta) * b^2 / (|delta| + hypot(delta, b))` eliminates cancellation completely and achieves **`1.20–1.88` sweeps/eigenvalue** with **`< 1.31e-12`** accuracy up to `N = 256`.
