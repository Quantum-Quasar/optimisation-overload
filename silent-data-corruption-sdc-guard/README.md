# Silent Data Corruption (SDC) ABFT Guard for FP8/FP4 Tensor Core GEMMs

**Wave 22 (7-Loop Extension 5/7 — Reliability & Fault Tolerance Frontiers)**

## Problem Statement

At 16K–100K GPU scale, transient SRAM, register, and Tensor Core bit-flips that escape ECC—**Silent Data Corruption (SDC)**—silently poison forward activations and backward gradients, contaminating AdamW momentum states and triggering irrecoverable loss spikes hours into training.

Standard defenses fail along opposite axes:
- **Dual Modular Redundancy (DMR)** recomputes every GEMM (`2×` FLOPs, `100%` overhead), permanently forfeiting `50%` of cluster capacity.
- **Naive low-precision ABFT** (all-ones checksums $e^T A B$ or static thresholds $\tau$) either misses anti-symmetric dual bit-flips (`0%` detection) or suffers catastrophic false-positive/false-negative swings as low-precision rounding noise grows with inner dimension $K$ and tensor scale.
- **Loss-spike-only reactive rollback** wastes multi-hundred-step checkpoint intervals (tens of thousands of GPU-hours per incident).

## Novel Algorithms

1. **`RandProj-FP32-ABFT`** (`sdc_abft.py::RandProjFP32ABFT`)
   - Draws $r=2$ independent **Rademacher-Continuous** FP32 sketch rows $U_{p,i} = s_{p,i}(1 + \eta_{p,i})$ with $s_{p,i} \sim \text{Unif}\{\pm 1\}$ and $\eta_{p,i} \sim \text{Unif}[0, 0.5]$.
   - Guarantees $|U_{p,i}| \in [1.0, 1.5]$ (**zero near-zero dead rows**) and $\Pr(U_{p,i_1} = U_{p,i_2}) = 0$ (**zero anti-symmetric nullspace**).
   - Evaluates $P = U A_q$, $S_{\text{ref}} = P B_q$, and $S_{\text{obs}} = U C$ in FP32 with an **Adaptive Higham-RMS Threshold** $\tau_{p,j}(K, u_{\text{acc}}, u_{\text{out}})$ that adapts to matrix norms, reduction length $K$, and epilogue precision while remaining immune to self-masking.
   - Explicitly flags `NaN`/`Inf` exponent bit-flips before threshold comparison.

2. **`TileGuard-ABFT + Online Rollback-on-Detect`** (`sdc_abft.py::TileGuardABFT`)
   - Partitions $M$ rows into $T = \lceil M / B_M \rceil$ tiles for post-cast quantized (BF16/FP8) GEMMs, reducing projected epilogue rounding noise by $\sqrt{M / B_M}$ while keeping FLOP overhead $< 0.50\%$ at $N=4096, T=8$.
   - On detection in tile $t$, recomputes **only tile $t$** in-place and re-verifies before downstream layers consume $C$.

## Headline Quantitative Results

| Pathway | Verdict | FLOP Overhead ($N=4096$) | SDC Detection | Clean FPR | 100K-GPU Goodput |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`RandProj-FP32-ABFT` ($r=2$)** | `[PROMISING]` | **0.1465%** ($682.7\times$ < DMR) | **100.00%** (FP8 & FP4 sign/exp) | **0.0000%** (0/300) | **99.85%** (164.8 wasted GPU-h) |
| **`TileGuard-ABFT` + Rollback ($T=8$)** | `[PROMISING]` | **0.4883%** ($204.8\times$ < DMR) | **100.00%** (200/200 BF16 catastrophic + exact recovery) | **0.0000%** | **99.85%** |
| **Pure Lean 4.36.0 Proofs (`proofs.lean`)** | `[PROMISING]` | — | 18 machine-checked theorems (`Init` only, 0 `sorry`, 0 custom axioms) | — | — |
| **DMR ($2\times$ Recomputation)** | `[NOT PROMISING]` | **100.00%** | 100.00% | 0.0000% | **50.00%** (111,111.1 wasted GPU-h) |
| **All-Ones Checksum ($e^T A B$)** | `[NOT PROMISING]` | 0.0732% | **0.00%** (0/200 anti-symmetric dual flips) | 0.0000% | Silent corruption |
| **Fixed Threshold ($\tau$ static)** | `[NOT PROMISING]` | 0.1465% | **0.00%** (loose $\tau=10$ on $\sigma=0.05$ layers) | **100.0%** (tight $\tau=10^{-2}$ on $K=8192$ BF16) | Stalled or blind |
| **Loss-Spike-Only Rollback** | `[NOT PROMISING]` | 0.0000% | Delayed (150-step lag) | 0.0000% | **82.03%** (24,333.3 wasted GPU-h) |

## Files

- `sdc_abft.py`: Quantizers (FP8-E4M3FN, FP8-E5M2, MXFP4-E2M1, BF16), hardware bit-flip injectors, `RandProjFP32ABFT`, `TileGuardABFT`, dead-end baselines, and 100K-GPU goodput simulator.
- `proofs.lean`: 18 machine-checked theorems in pure Lean 4.36.0 core (`Init` only).
- `PROOFS.md`: Mathematical derivations, Higham-RMS threshold analysis, anti-self-masking proof, and Lean theorem index.
- `verify.py`: Deterministic verification entrypoint (`seed=42`, exits `0` on `PASS`).
- `tests/test_sdc_abft.py`: Unit, numerical-parity, and dead-end falsification pytest suite.
- `claim.json`: Canonical v1 machine-readable verification contract.

## Reproduction Commands

```bash
/usr/bin/lean silent-data-corruption-sdc-guard/proofs.lean
python3 silent-data-corruption-sdc-guard/verify.py
pytest -q silent-data-corruption-sdc-guard/
```
