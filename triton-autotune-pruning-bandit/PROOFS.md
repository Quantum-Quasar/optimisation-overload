# Formal Proofs: Triton Kernel Autotuning Search-Space Pruning via Successive-Halving Bandits

All 11 theorems are machine-checked in pure Lean 4.36.0 core (`Init` only, zero Mathlib, `0 sorry`, `0` custom axioms) in `proofs.lean`.

## 1. Static Hardware-Constraint Feasibility (Theorems 1–5, 11)

For an FP16/BF16 Triton GEMM kernel with tile dimensions $(B_M, B_N, B_K)$, warp count $W$, and software pipeline depth $S$:
- Shared-memory footprint:
  $$\text{SMEM}(B_M, B_N, B_K, S) = (B_M + B_N) \cdot B_K \cdot 2 \cdot S$$
- Per-thread register demand:
  $$R(B_M, B_N, B_K, W, S) = \left\lfloor \frac{B_M B_N}{32 W} \right\rfloor + 24 + 8 S + \left\lfloor \frac{B_K}{8} \right\rfloor$$

- **Theorems 1–2**: The canonical H100 tile `(128, 128, 64, S=3)` uses exactly `98,304` bytes, leaving `135,168` bytes of headroom under the `228 KiB` (`233,472` B) SMEM limit.
- **Theorem 3**: Oversized tiles such as `(256, 128, 128, S=5)` exceed `233,472` B and are pruned at zero JIT compile cost.
- **Theorems 4–5**: `(128, 128, 64, W=8, S=3)` requires `120 <= 255` regs/thread, whereas under-warped `(256, 128, 64, W=4, S=3)` exceeds `255` regs/thread and spills.
- **Theorem 11**: `smemBytes` is strictly monotone in `stages` for any positive tile footprint.

## 2. Successive-Halving Budget Conservation & Speedup (Theorems 6–9)

Under a 5-rung geometric halving schedule ($\eta = 2$, fidelity rungs $b_r \in \{1, 2, 4, 8, 16\}$) starting from $n_0$ feasible candidates:
$$B_{\text{SHA}}(n_0) = \sum_{r=0}^{4} \left\lfloor \frac{n_0}{2^r} \right\rfloor 2^r \le 5 n_0$$

- **Theorems 6–7**: For $n_0 = 48$ roofline-anchored arms vs $N = 240$ exhaustive grid configs at $b_{\max} = 16$, $B_{\text{SHA}}(48) = 240$ reps vs $B_{\text{exh}}(240, 16) = 3840$ reps — an exact **16x** repetition reduction.
- **Theorems 8–9**: For every $n_0 \ge 1$, $B_{\text{SHA}}(n_0) \le 5 n_0$ and $3 \cdot B_{\text{SHA}}(n_0) < 16 n_0$, proving SHA strictly uses less than $1/3$ of full-fidelity reps even on the pre-filtered set alone.

## 3. Confidence-Interval Optimal Arm Survival (Theorem 10)

When empirical throughput noise is bounded by $|\hat{\mu}_i - \mu_i| \le \epsilon$, any suboptimal arm with true gap $\Delta = \mu^* - \mu_i > 2\epsilon$ satisfies $\hat{\mu}_i \le \mu_i + \epsilon < \mu^* - \epsilon \le \hat{\mu}^*$, guaranteeing top-1 survival across rungs.
