# Ledger: Distributed 3D Slab/Pencil FFT & Truncated-Mode FNO for Global Weather Emulation
- **Directory:** `fno-spectral-fft-3d-weather-opt/`
- **Audit Section(s):** `Sec 9.2 (Wave 41-42 — Scientific AI: Distributed 3D FNO Kernels)`
- **Verification Contract:** `python3 fno-spectral-fft-3d-weather-opt/verify.py` (`PASS`)
- **Last Updated:** Wave 41–42 / Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Pruned-Pencil-FNO-AllToAll`** | `[PROMISING]` | Bit-exact FP64 parity (`0.000e+00`) vs full 3D FNO; scales to `256/256` GPUs (`4.0x` vs 1D slab ceiling), cuts per-GPU All-to-All traffic `7.11x`, and speeds up `512x512x64` step `7.7x` (`0.42 -> 0.05 ms`) | Exact (`0.000e+00` FP64 parity; 10 Lean 4.36.0 theorems) | Requires $K_z < N_z/2$ and $2K_y < N_y$ (standard in FNO weather models) |
| **`Overlap-Factorized-Tucker-FNO`** | `[PROMISING]` | Exact FP64 parity (`2.132e-14`) on rank-$r$ operators; `64.0x` spectral weight compression (`C=128, r=16`) and `8.7x` end-to-end 256-GPU step speedup via overlapped micro-chunk All-to-All | Exact for rank-$r$ spectral tensors | Approximation error depends on spectral channel rank when $r < C$ |
| **`Slab-1D-Decomp-FullGrid`** | `[NOT PROMISING]` | Hard scaling ceiling at `64/256` GPUs (`Nz=64`), `7.11x` higher per-GPU All-to-All traffic (`0.34 ms` comm / `0.42 ms` total; `8.7x` slower) | Exact reference | Vertical atmospheric levels $N_z \ll P$ cap 1D slab parallelism |
| **`Naive-Spatial-Halo-Conv3x3`** | `[NOT PROMISING]` | Even an oracle 4-layer $3\times 3\times 3$ local stencil incurs `49.60%` relative $L_2$ error on a global 3D Poisson/Rossby Green's function | Exact lower bound (Lean Theorem 9) | Receptive field radius $L=4 < N/2$ cannot propagate global teleconnections |
| **`Aggressive-Mode-Drop-K2`** | `[NOT PROMISING]` | Over-truncating to $K=2$ incurs `54.65%` relative $L_2$ error on 3D Kolmogorov $k^{-5/3}$ turbulence | Exact numerical counterexample | Discards mesoscale baroclinic/turbulent energy cascade |

## Reusable Verified Primitives (For Other Problems)
- **`Early-Pruned-2D-Pencil-FFT` (`simulator.py:pruned_pencil_fno_forward`, Lean Theorems 2–6):** Bit-exact separable 3D FFT pipeline that truncates frequencies immediately after each 1D transform before All-to-All transposes.
- **`Tucker-Spectral-Contraction` (`simulator.py:tucker_factorized_spectral_forward`, Lean Theorems 7–8):** Low-rank Tucker channel projection cutting spectral weight memory `64.0x` with overlapped communication.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** `Slab-1D-Decomp-FullGrid` — partitioning 3D weather grids along vertical axis $N_z$ and performing unpruned full-grid All-to-All transposes.
  - **`breaks_at`:** At $N_z = 64$ vertical levels on $P = 256$ GPUs, 192 GPUs sit idle (`active = 64/256`) and unpruned All-to-All consumes `0.34 ms` (`81%` of `0.42 ms` step time, `7.11x` more bytes/GPU than pruned pencil).
  - **`salvage`:** 1D slab decomposition requires only 1 transpose instead of 2 when $P \le N_z/2$.
  - **`closeness`:** Competitive only on small clusters ($P \le 32$) with $K \approx N/2$ (no mode truncation).
- **`kind`:** `counterexample`
  - **`strategy`:** `Naive-Spatial-Halo-Conv3x3` — replacing global FNO spectral layers with local $3\times 3\times 3$ halo-exchanged convolutions to avoid All-to-All communication.
  - **`breaks_at`:** On a $32^3$ periodic 3D elliptic/Rossby PDE, a 4-layer $3\times 3\times 3$ stencil has radius $4 < 16$ and suffers a provable `49.60%` relative $L_2$ error lower bound.
  - **`salvage`:** Local convolutions remain useful as skip-connection high-frequency residual branches alongside FNO spectral layers.
  - **`closeness`:** Works only for strictly hyperbolic/local short-timestep dynamics with CFL radius $\le L$.
- **`kind`:** `regime_inversion`
  - **`strategy`:** `Aggressive-Mode-Drop-K2` — aggressively truncating FNO to $K=2$ modes to minimize All-to-All bytes.
  - **`breaks_at`:** On 3D Kolmogorov $k^{-5/3}$ turbulence ($N=32^3$), $K=2$ loses `54.65%` relative $L_2$ energy, destroying mesoscale weather fronts.
  - **`salvage`:** Moderate truncation ($K \in [16, 32]$ on $512^2$) captures global + synoptic scales while still cutting comm `>7x`.
  - **`closeness`:** Viable only for smooth low-wavenumber linear diffusion PDEs with exponential spectral decay.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Pruned-Pencil-FNO-AllToAll` with FP8 quantized All-to-All collectives (`quantized-comm-collectives/`) for an additional `2x` fabric reduction on 1024-GPU climate runs.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 9.2:** `[Empirical Note — Promising]` `Pruned-Pencil-FNO-AllToAll` + `Overlap-Factorized-Tucker-FNO` (`fno-spectral-fft-3d-weather-opt/`, 10 Lean 4.36.0 core theorems) achieve bit-exact FP64 parity (`0.000e+00`), unlock `256/256` GPU scaling (`4x` over 1D slab ceiling), cut per-GPU All-to-All traffic `7.11x`, compress spectral weights `64.0x`, and deliver `7.7x–8.7x` step speedup on $512\times 512\times 64$ weather grids.
- **Section 9.2:** `[Empirical Note — Not Promising / Falsified]` 1D slab full-grid FNO (`64/256` GPU ceiling, `8.7x` slower), local $3\times 3\times 3$ halo conv (`49.60%` global PDE error lower bound), and aggressive $K=2$ truncation (`54.65%` turbulence error) are falsified in `fno-spectral-fft-3d-weather-opt/`.
