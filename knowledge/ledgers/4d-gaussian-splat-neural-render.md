# Ledger: Dynamic 4D Gaussian Splatting (4DGS) Tile-Sorting, Temporal Pruning & SH Bandwidth Bounds vs Neural Radiance Caches
- **Directory:** `4d-gaussian-splat-neural-render/`
- **Audit Section(s):** `Sec 6.3 / Wave 20 (Neural Rendering Frontiers)`
- **Verification Contract:** `python3 4d-gaussian-splat-neural-render/verify.py` (`PASS`)
- **Last Updated:** Wave 20 / Loop 3 of 7 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`SpatioTemp-Tile4DGS`** (Static/Dynamic Split Sort Cache + Certified `T<=0.005` Early-Exit + Adaptive SH Quantization + Depth-Chunked Porter-Duff Tile Splitting) | `[PROMISING]` | **`3.50×–4.27×` HBM reduction** (`4K 10M`: `10.65 GB -> 2.49 GB`), **`13.49×` SH compression** (`>=3.2×` worst-case), **`40.21 dB` PSNR** (`>=34 dB`), **`4.65×` makespan speedup** (`21.0% -> 99.85%` SM util under `450×` localized foreground skew), **`4.32×–9.25×` FPS** on RTX 4090 (`5.14×–14.23×` on H100-SXM5) | Approximate (`40.21 dB` PSNR; Porter-Duff split is FP32-exact `1.07e-6`; transmittance error `<=0.005` certified) | Dominates across `2M–10M` splats when dynamic fraction `f_dyn <= 0.50`; split-sort exact crossover at `f_dyn = (P-1)/P = 83.3%` for `P=6` passes. |
| **`Hybrid-4DGS-NRC`** (Near/Dynamic `SpatioTemp-Tile4DGS` + Far-Field Compact Neural Radiance Cache) | `[MIXED]` | **`4.51×–8.05×` HBM reduction** (`4K 10M`: `10.65 GB -> 1.32 GB`, `421.5 FPS` RTX 4090 / `771.9 FPS` H100), **`38.15 dB` PSNR** on smooth far-field shells, but collapses to **`27.81 dB`** (`<34 dB`) on high-frequency checkerboard far-walls | Approximate (`38.15 dB` smooth BG; `27.81 dB` high-freq BG) | Wins on outdoor/large-environment scenes with `>=40%` smooth static background; breaks on high-frequency or parallax-heavy backgrounds. |
| **Dead End D1: `Full-4DGS-NaiveSort`** (Per-Frame Global 64-Bit Radix Sort Over All Static + Dynamic Splats) | `[NOT PROMISING]` | Moves `10.65 GB/frame` at `4K 10M` (`4.27×` excess HBM vs `SpatioTemp-Tile4DGS`), capping RTX 4090 at `48.8 FPS` and H100 at `59.5 FPS` | Exact | Re-sorting static background pairs every frame wastes `2(P-1) M_stat B_kv` HBM bytes whenever `f_dyn < 5/6`. |
| **Dead End D2: `Uniform-FP32-SH3`** (Full Degree-3 FP32 SH `192 B/splat` on Sub-Pixel / Distant Splats) | `[NOT PROMISING]` | Wastes `81.4%` of raw splat state; dropping deg 1–3 on all `55%` sub-pixel splats (`r < 1.35 px`) retains **`63.87 dB` PSNR** (`0.00 dB` perceptible loss) while adaptive SH cuts SH bytes **`13.49×`** (`32×` on sub-pixel) | Exact (unnecessary precision) | Higher-order SH bands on sub-pixel splats are below display quantization noise floor; uniform FP32 SH3 saturates HBM for zero perceptual gain. |
| **Dead End D3: `Unsplit-16x16-Tiles`** (1 Threadblock per `16×16` Tile Under Severe Localized Foreground Skew) | `[NOT PROMISING]` | Collapses mean SM utilization to **`21.0%`** (`780,427` vs `167,771` makespan = `4.65×` tail stall) under `12` localized foreground hotspot tiles (`450×` skew), dragging RTX 4090 from `553.6 FPS` to `59.8 FPS` | Exact | Any tile with `L_t > W_total / N_SM` creates a hard single-SM tail barrier regardless of GPU block scheduling order. |
| **Dead End D4: `Aggressive-AlphaPrune`** (Fixed-Threshold Opacity Pruning `alpha < 0.05–0.08`) | `[NOT PROMISING]` | Drops PSNR to **`31.16 dB`** (`alpha < 0.05`) and **`25.04 dB`** (`alpha < 0.08`, `-8.96 dB` below `34 dB` gate) by erasing thin semi-transparent edges while pruning only `7.1%–12.0%` of splats | Lossy (fails `>=34 dB` gate) | Thin semi-transparent hair, glass, and volumetric edges accumulate visibly across depth despite low per-splat opacity (`alpha in [0.025, 0.068]`). |
| **Dead End D5: `Pure-NRC-Raymarch`** (32-Sample/Pixel Hash-Grid + MLP Ray-Marching Without Splat Frontend) | `[NOT PROMISING]` | Collapses to **`27.8 FPS`** at `4K` on RTX 4090 (`9.75×` slower than `SpatioTemp-Tile4DGS`) and **`26.65 dB` PSNR** on sharp dynamic foreground scenes | Lossy (`26.65 dB`) | High per-pixel MLP FLOPs (`786k FLOPs/px`) + `40%` L2 hash-grid misses cannot match rasterized 4DGS at `4K 60–120 FPS`. |

## Reusable Verified Primitives (For Other Problems)
- **`CertifiedTransmittanceEarlyExit`** (`4d-gaussian-splat-neural-render/proofs.lean`: `early_termination_tail_error_bound`, `early_termination_eps_corollary`): Exact fixed-point telescoping proof that terminating alpha-blending at $T_k \le \varepsilon$ bounds per-channel color error by $\le \varepsilon C_{\max}$ (guaranteeing $\text{PSNR} \ge -20\log_{10}(\varepsilon)$). Reusable in volumetric rendering, NeRF/NRC ray-marching, and differentiable splatting.
- **`AssociativePorterDuffTileSplit`** (`4d-gaussian-splat-neural-render/proofs.lean`: `porter_duff_assoc`, `tile_split_makespan_upper_bound`; `scene_rasterizer.py`: `render_4dgs_frame(chunk_size=...)`): Proves strict associativity of $(C_A, T_A) \circ (C_B, T_B) = (C_A + T_A C_B, T_A T_B)$ and Graham's makespan bound $S \cdot M_{\max} \le W + (S-1)\tau$. Reusable in any GPU tile-based rasterizer or imbalanced parallel scan/reduction kernel.
- **`SplitSortCrossoverBound`** (`4d-gaussian-splat-neural-render/proofs.lean`: `split_sort_traffic_identity`, `split_sort_crossover_iff`): Exact algebraic crossover proving cached static + $P$-pass dynamic radix sort + linear merge beats full $P$-pass sort iff $M_{\text{dyn}} \le (P-1) M_{\text{stat}}$ ($f_{\text{dyn}} \le (P-1)/P$). Reusable in dynamic BVH/particle/point-cloud GPU sorters.
- **`AdaptiveSHFootprintBound`** (`4d-gaussian-splat-neural-render/proofs.lean`: `sh_adaptive_compression_bound`, `sh_subpixel_32x_compression`; `scene_rasterizer.py`: `quantize_sh_adaptive`): Guarantees $\ge 3.2\times$ worst-case and $32\times$ sub-pixel SH byte compression via FP16 DC + symmetric INT8 AC bands.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Re-sorting all `2M–10M` static and dynamic 4D Gaussians from scratch every frame using a global 6-pass 64-bit radix sort (`Full-4DGS-NaiveSort`).
  - **`breaks_at`:** `N >= 5M` splats at `1080p/4K` (`4.81–10.65 GB/frame` HBM traffic, capping RTX 4090 at `48.8–59.8 FPS` before reaching `60–120 FPS`) whenever static fraction `1 - f_dyn > 1/P` (`16.7%` for `P=6`).
  - **`salvage`:** The 6-pass 8-bit radix sort primitive itself remains optimal for the *dynamic* subset `M_dyn` and periodic keyframe refreshes.
  - **`closeness`:** Still optimal only when `f_dyn > (P-1)/P = 83.3%` (e.g., full-scene chaotic particle explosions or fast-spinning camera invalidating every tile every frame).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Uniform degree-3 FP32 Spherical Harmonics (`48` floats = `192 B/splat`) across all splats including distant sub-pixel Gaussians (`Uniform-FP32-SH3`).
  - **`breaks_at`:** Any splat with projected screen radius `r < 1.35 px` or specular band RMS `< 0.015`, where degrees 1–3 consume `186 B/splat` (`96.9%` of SH bytes) while changing image PSNR by `< 0.001 dB` (`63.87 dB` PSNR when dropped).
  - **`salvage`:** Degree-2/3 SH remains valuable for large (`r >= 1.75 px`), glossy foreground splats (~`15%–20%` of scene) when quantized to FP16 DC + INT8 AC (`36–60 B`).
  - **`closeness`:** Only justified for close-up chrome/mirror hero assets covering `>80%` of splats where every Gaussian exhibits strong view-dependent specularity.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Unsplit 1-threadblock-per-`16×16`-tile rasterization under localized foreground depth-complexity skew (`Unsplit-16x16-Tiles`).
  - **`breaks_at`:** Localized foreground hotspots where `fg_hotspot_tiles << N_SM` and `max_tile_load > W_total / N_SM` (`12` tiles at `450×` skew on `128` SMs drops mean SM utilization to `21.0%` and causes a `4.65×` makespan stall).
  - **`salvage`:** Unsplit `16×16` tiles remain fast and zero-overhead on background/mid-field tiles with `L_t <= τ` (`τ = 512`), so splitting should be triggered selectively only when `L_t > τ`.
  - **`closeness`:** Works without splitting only when `max_tile_load <= W_total / N_SM` (uniformly distributed scenes or `fg_hotspot_tiles > N_SM`).
- **`kind`:** `counterexample`
  - **`strategy`:** Aggressive fixed-threshold opacity pruning (`Aggressive-AlphaPrune`, dropping splats with peak `alpha < 0.05` or `0.08`) to cut splat count and HBM traffic.
  - **`breaks_at`:** `alpha_thresh >= 0.05` on scenes with thin semi-transparent edges (hair, glass, volumetric wisps with `alpha in [0.025, 0.068]`): PSNR collapses to `31.16 dB` at `0.05` and `25.04 dB` at `0.08` (violating `>=34 dB` parity) while pruning only `7.1%–12.0%` of splats.
  - **`salvage`:** Safe temporal visibility culling at `alpha_eff < 1/255` (`0.00392`) retains `100.0 dB` exact parity while culling temporally inactive 4D splats outside their `[tau - 3*s_t, tau + 3*s_t]` lifespan.
  - **`closeness`:** Aggressive opacity pruning only preserves `>=34 dB` on strictly opaque, hard-surface CAD scenes with zero semi-transparent wisps or anti-aliased thin geometry.
- **`kind`:** `regime_inversion`
  - **`strategy`:** Pure Neural Radiance Cache ray-marching (`Pure-NRC-Raymarch`, 32 samples/px + 2-layer width-64 MLP + 16-level hash grid) as a replacement for 4DGS.
  - **`breaks_at`:** `4K` resolution (`8.29M` pixels $\times$ `32` samples = `265M` MLP evaluations/frame -> `27.8 FPS` on RTX 4090, `9.75×` slower than `SpatioTemp-Tile4DGS`) and sharp dynamic foregrounds (`26.65 dB` PSNR).
  - **`salvage`:** A *single-query-per-pixel* compact NRC shell composited behind `SpatioTemp-Tile4DGS` (`Hybrid-4DGS-NRC`) eliminates ray-marching FLOPs and cuts HBM `4.51×–8.05×` on smooth far-field backgrounds (`38.15 dB`).
  - **`closeness`:** Pure NRC is competitive only at low resolution (`<=720p`) or on ultra-memory-constrained devices (`<64 MB` VRAM) where storing millions of explicit splats is impossible.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `SpatioTemp-Tile4DGS` with hierarchical `8×8` sub-tile spatial splitting + warp-level ballot early-exit for sub-tile transmittance skew.
- [ ] Formalize quantized SH rate-distortion error bounds in Lean 4 using fixed-point `L2` error inequalities.
- [ ] Prototype a CUDA/Triton persistent-kernel implementation of associative Porter-Duff depth-chunked rasterization on H100/B200.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 6.3:** `[Empirical Note — Promising]` **`SpatioTemp-Tile4DGS`** (`4d-gaussian-splat-neural-render/`) cuts `2M–10M`-splat 4DGS HBM traffic `3.50×–4.27×`, compresses SH state `13.49×` (`>=3.2×` certified worst-case), eliminates `4.65×` localized foreground SM tail stalls (`21.0% -> 99.85%` SM util via associative Porter-Duff depth-chunking), and holds `40.21 dB` PSNR (`>=34 dB` parity), with 9 theorems machine-checked in pure Lean 4.36.0 core.
- **Section 6.3:** `[Empirical Note — Not Promising / Falsified]` Global per-frame static+dynamic radix sorting (`4.27×` excess HBM at `4K 10M`), uniform FP32 deg-3 SH on sub-pixel splats (`63.87 dB` when dropped), unsplit `16×16` tiles under localized foreground skew (`21.0%` SM util), aggressive opacity pruning (`alpha < 0.05–0.08` collapses PSNR to `25.04–31.16 dB`), and pure 32-sample NRC ray-marching (`27.8 FPS` at `4K`, `26.65 dB`) are falsified in `knowledge/ledgers/4d-gaussian-splat-neural-render.md`.
