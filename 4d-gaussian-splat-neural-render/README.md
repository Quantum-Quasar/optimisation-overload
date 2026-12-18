# 4D Gaussian Splatting (4DGS): Tile-Sorting, Temporal Pruning & Spherical-Harmonics Bandwidth Bounds vs Neural Radiance Caches

## Problem Statement
Dynamic 4D Gaussian Splatting (4DGS) renders photorealistic dynamic scenes at `60–120 FPS`, but naive implementations hit three severe hardware walls at production scale (`2M–10M` Gaussians, 1080p–4K):
1. **Per-frame global radix sort saturation:** Re-sorting all $M = N \cdot \bar{K}$ static + dynamic key-value pairs (`6` 8-bit passes $\times$ `2` R/W $\times$ `12 B/pair`) moves up to `10.65 GB/frame` at 4K `10M` splats, saturating HBM bandwidth.
2. **Degree-3 FP32 Spherical Harmonics (SH) bloat:** Storing `48` FP32 floats (`192 B/splat`) accounts for `81.4%` of raw splat state, even on sub-pixel diffuse background splats.
3. **Foreground tile-imbalance SM tail stalls:** Assigning 1 threadblock per `16×16` tile under localized foreground depth skew (`max_tile_load >> W_total / N_SM`) leaves `>75%` of GPU SMs idle during the straggler tail.

---

## Novel Algorithms

### 1. `SpatioTemp-Tile4DGS` (`[PROMISING]`)
Combines four mathematically certified primitives:
- **Static/Dynamic Split Radix-Sort Caching:** Caches static splat tile-depth order across keyframes (`K_kf = 16`), sorting only the `f_dyn` dynamic fraction and executing a single $O(M)$ linear merge (strictly beats full $P$-pass radix sort iff $f_{\text{dyn}} \le (P-1)/P = 83.3\%$ for $P=6$).
- **Certified Transmittance-Cutoff Early Termination:** Terminates tile rasterization once $\max_{p \in \text{warp}} T_p \le \varepsilon = 0.005$, guaranteeing worst-case channel error $\le \varepsilon$ (`>=46.02 dB` theoretical floor; `99.67 dB` empirical).
- **Adaptive SH-Degree + Mixed-Precision Quantization:** Assigns degree $d_i \in \{0, 1, 2, 3\}$ (`6 B / 12 B / 36 B / 60 B`) using screen-space radius and band RMS energy, guaranteeing $\ge 3.2\times$ worst-case SH compression and `32×` on sub-pixel splats (`13.49×` empirical).
- **Warp-Balanced Associative Depth-Chunked Tile Splitting:** Splits heavy tiles ($L_t > \tau = 512$) into $B_t = \lceil L_t / \tau \rceil$ depth chunks scheduled across SMs and reduced via the associative Porter-Duff over-operator $(C_A, T_A) \circ (C_B, T_B) = (C_A + T_A C_B, T_A T_B)$ (FP32 max diff `1.07e-6`, `136.86 dB`).

### 2. `Hybrid-4DGS-NRC` (`[MIXED]`)
Routes near/mid/dynamic splats to `SpatioTemp-Tile4DGS` while offloading distant static background shells ($z > z_{\text{cut}}$) to a compact hash-grid/MLP Neural Radiance Cache (1 query/pixel). Cuts HBM traffic `4.51×–8.05×` at `38.15 dB` PSNR on smooth sky/horizon shells, but breaks (`27.81 dB < 34 dB`) on high-frequency patterned far-walls.

---

## Headline Quantitative Results

### Pixel-Level Quality & Parity (Deterministic 4DGS Rasterizer vs Unpruned FP32 Reference)
| Pathway | PSNR (dB) | Max Channel Err | SH Compression | Verdict |
| :--- | ---: | ---: | ---: | :--- |
| Unpruned FP32 4DGS Reference | `∞` (ref) | `0.0` | `1.00×` | Baseline |
| Depth-Chunked Porter-Duff Only (`τ=32`) | **`136.86`** | `1.07e-6` | `1.00×` | Exact FP32 |
| Transmittance Early-Exit Only (`ε=0.005`) | **`99.67`** | `0.000904 <= 0.005` | `1.00×` | Certified |
| Sub-Pixel Deg-0 Ablation (`r < 1.35 px`) | **`63.87`** | — | `32.0×` (sub-px) | Falsifies D2 |
| **`SpatioTemp-Tile4DGS` (Full Stack)** | **`40.21`** | — | **`13.49×`** | **`[PROMISING]`** |
| **`Hybrid-4DGS-NRC` (Smooth Far BG)** | **`38.15`** | — | **`13.49×` + BG offload** | **`[MIXED]`** |
| `Hybrid-4DGS-NRC` (High-Freq Far Wall) | `27.81` | — | — | `breaks_at` |
| Dead End D4: Aggressive Prune (`α < 0.05`) | `31.16` | — | `1.00×` | `[NOT PROMISING]` |
| Dead End D4: Aggressive Prune (`α < 0.08`) | `25.04` | — | `1.00×` | `[NOT PROMISING]` |
| Dead End D5: Pure-NRC Ray-Marching | `26.65` | — | — | `[NOT PROMISING]` |

### Production-Scale Hardware Roofline (RTX 4090 / H100-SXM5, `2M–10M` Splats)
| Workload | Naive 4DGS HBM / FPS (4090) | `SpatioTemp-Tile4DGS` HBM / FPS (4090) | HBM Cut | 4090 / H100 FPS Speedup | `Hybrid-4DGS-NRC` HBM / FPS (4090) | Pure-NRC FPS (4090) |
| :--- | :---: | :---: | ---: | :---: | :---: | ---: |
| `1080p_2M_indoor_balanced` | `1.71 GB` / `344.5` | `0.49 GB` / `1487.6` | **`3.50×`** | `4.32×` / `5.14×` | `0.38 GB` / `1560.1` (`4.51×` HBM) | `111.3` |
| `1080p_5M_fg_skew100x` | `4.81 GB` / `59.8` | `1.23 GB` / `553.6` | **`3.91×`** | `9.25×` / `14.23×` | `0.67 GB` / `917.4` (`7.19×` HBM) | `111.3` |
| `4K_10M_outdoor_pan` | `10.65 GB` / `48.8` | `2.49 GB` / `271.1` | **`4.27×`** | `5.55×` / `6.69×` | `1.32 GB` / `421.5` (`8.05×` HBM) | `27.8` |
| `1080p_4M_high_motion` (`f_dyn=0.45`) | `3.72 GB` / `107.0` | `1.65 GB` / `467.6` | `2.25×` | `4.37×` / `7.18×` | `1.31 GB` / `547.4` (`2.84×` HBM) | `111.3` |

Under localized foreground skew (`12` hotspot tiles on `128` SMs, `450×` max/median), unsplit `16×16` tiles drop to **`21.0%` mean SM utilization** (`780,427` makespan); depth-chunked tile splitting (`τ=512`) recovers **`99.85%` SM utilization** (`167,771` makespan = **`4.65×` makespan speedup**).

---

## Reproduction & Verification
```bash
# 1. Machine-check all 9 pure Lean 4.36.0 core theorems (Init only, 0 sorry, 0 custom axioms)
/usr/bin/lean 4d-gaussian-splat-neural-render/proofs.lean

# 2. Run deterministic verification contract (exits 0 on PASS)
python3 4d-gaussian-splat-neural-render/verify.py

# 3. Run unit and parity test suite
pytest -q 4d-gaussian-splat-neural-render/

# 4. Run full benchmark printout
python3 4d-gaussian-splat-neural-render/benchmarks.py
```
