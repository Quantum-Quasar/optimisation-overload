# Ledger: Low-Discrepancy Sobol-Sequence Stochastic-Computing Bitstream MACs
- **Directory:** `stochastic-computing-bitstream-nn/`
- **Audit Section(s):** Wave 51 — Low-Discrepancy Sobol-Sequence Stochastic-Computing Bitstream MACs
- **Verification Contract:** `python3 stochastic-computing-bitstream-nn/verify.py` (`PASS`) + `/usr/bin/lean stochastic-computing-bitstream-nn/proofs.lean` (`PASS`, 9 theorems, 0 `sorry`) + `pytest -q stochastic-computing-bitstream-nn/` (`PASS`)
- **Last Updated:** Wave 51 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Sobol-LD-Bipolar-XNOR-APC`** (2D Sobol + XNOR + APC) | `[PROMISING]` | $L=64$ RMSE **`0.18181`** (`5.51x` < LFSR), **`5.0x`** fewer NAND2 gates than INT8 (`84` vs `420`), `204.8 fJ/MAC` (`< 280 fJ` INT8). | `0.00e+00` on dyadic Sobol(64) products + 9 Lean 4.36.0 theorems. | Optimal for area-starved 28nm always-on sensor-edge neural accelerators. |
| **`Progressive-EarlyExit-Sobol-SC`** (Nested $L \in \{16,32,64\}$) | `[PROMISING]` | Cuts avg cycles to **`27.47`** (`2.33x` faster than $L=64$) and energy to **`83.2 fJ/MAC`** (`3.37x` < INT8) at `93.33%` acc (`-0.83%` vs fixed 64). | Exact power-of-2 $(0,m,2)$-net prefix nesting proved in Lean 4. | Zero-restart early termination works cleanly on margin-separable sensor frames. |
| **`LFSR-Pseudorandom-SC-MAC`** (Dead End D1) | `[NOT PROMISING]` | $L=64$ RMSE `1.00254` (`5.51x` worse); iso-accuracy $L=2048$ burns **`5734.4 fJ/MAC`** (**`20.5x`** worse than Binary INT8). | Deterministic sweep + Lean 4 `lfsr_energy_wall_exceeds_20x_int8`. | $O(1/\sqrt{L})$ Monte Carlo decay destroys energy efficiency before reaching NN accuracy. |
| **`SameSeed-Correlated-Sobol-XNOR`** (Dead End D2) | `[NOT PROMISING]` | RMSE explodes to **`6.0057`** (`33.03x` worse) because $\text{SCC}=+1$ turns XNOR into $1 - |x-w|$ instead of $x \cdot w$. | Exact Lean 4 counterexample (`0.0` vs `-0.25` at $x=0.5, w=-0.5$). | Distinct Sobol dimensions (or FSM decorrelation) are mandatory for XNOR multiplication. |

## Reusable Verified Primitives (For Other Problems)
- **`Gray-Code 2D Sobol Generator` (`generate_sobol_2d`)**: Hardware-friendly XOR-only $(0, m, 2)$-net generator using Joe-Kuo direction numbers, achieving exact dyadic product parity in $L=2^m$ cycles.
- **`Prefix-Uniform Progressive Early Exit` (`progressive_early_exit_classifier`)**: Anytime inference primitive checking confidence at nested $L \in \{16, 32, 64\}$ checkpoints without resetting bitstreams.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** `LFSR-Pseudorandom-SC-MAC` — use cheap 16-bit Galois LFSRs to generate bipolar stochastic bitstreams for neural MACs.
  - **`breaks_at`:** Reaching Sobol $L=64$ accuracy requires $L \ge 2048$ LFSR cycles (`32x` latency), pushing switching energy to `5734.4 fJ/MAC` — **`20.5x` higher** than a standard 8-bit binary fixed-point MAC (`280 fJ`).
  - **`salvage`:** The 1-gate XNOR multiplier and APC adder tree are 100% reusable once the LFSR is replaced by a 2D Sobol generator.
  - **`closeness`:** Viable only for ultra-coarse $L \le 16$ image edge-detection filters where `>25%` random noise is acceptable.

- **`kind`:** `counterexample`
  - **`strategy`:** `SameSeed-Correlated-Sobol-XNOR` — share a single 1D Sobol generator between input $x$ and weight $w$ to save comparator/register gates.
  - **`breaks_at`:** Maximally correlated streams ($\text{SCC}=+1$) cause XNOR to compute $1 - |x - w|$ instead of $x \cdot w$, yielding `0.0` instead of `-0.25` at $(0.5, -0.5)$ and driving dot-product RMSE to `6.0057`.
  - **`salvage`:** Correlated streams are useful *only* for absolute-difference ($L_1$) or min/max operations (MUX/AND), never for XNOR multiplication.
  - **`closeness`:** Fixed immediately by assigning distinct Sobol dimensions (`u0, u1`) to activations and weights.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `Progressive-EarlyExit-Sobol-SC` to multi-layer CNNs with shared per-layer Sobol dimension rotation to avoid inter-layer correlation.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 51 / Sobol Stochastic Computing:** `[Empirical Note — Promising]` `Sobol-LD-Bipolar-XNOR-APC` + `Progressive-EarlyExit-Sobol-SC` (`stochastic-computing-bitstream-nn/`) cut $L=64$ RMSE by `5.51x` vs LFSR (`0.18181` vs `1.00254`), shrink 28nm gate area `5.0x` vs Binary INT8 (`84` vs `420` gates), and reduce energy `3.37x` (`83.2` vs `280.0 fJ/MAC`) via nested early exit (9 Lean 4.36.0 theorems).
- **Wave 51 / Sobol Stochastic Computing:** `[Empirical Note — Not Promising / Falsified]` LFSR-SC hits a `20.5x` energy wall (`5734.4 fJ`) at iso-accuracy $L=2048$, and sharing a Sobol dimension collapses XNOR into $1-|x-w|$ (`6.0057` RMSE).
