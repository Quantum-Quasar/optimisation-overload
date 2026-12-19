# Ledger: Fused SE(3) Frame-Attention & Invariant-Point-Attention Kernels for Protein Backbone Diffusion
- **Directory:** `protein-diffusion-se3-frame-opt/`
- **Audit Section(s):** `Sec 9.4 (Wave 48-49 — Scientific AI)`
- **Verification Contract:** `python3 protein-diffusion-se3-frame-opt/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `Fused-FlashIPA-SRAM` | `[PROMISING]` | `24.41x` B200 speedup (`N=1024`), `25.64x` (`N=2048`), `24.4x` HBM reduction, AI `2.3 -> 53.2 FLOP/B` | Yes (`1.73e-14` parity, `2.71e-14` SE(3)) | Eliminates 5D `(H,N,N,P,3)` HBM tensor via centered norm expansion + online softmax |
| `LocalFrame-Cayley-BlockSparse-IPA` | `[PROMISING]` | `192.6x` (`N=1024`) to `384.6x` (`N=2048`) B200 speedup at `k=32`; `5.89e-15` SO(3) orth err | Yes vs masked dense (`5.77e-15`) | Exact $k$-NN local-frame $T_{ij}$ + closed-form Cayley retraction; misses long-range contacts beyond $k$ |
| `Unfused-Dense-IPA-HBM` | `[NOT PROMISING]` | `2.3 FLOP/B` AI; `24.4x–25.6x` slower than fused SRAM | Yes (reference) | Bandwidth-starved by materializing `(H,N,N,P,3)` pairwise displacements in HBM |
| `Naive-Euler-SO3-Update` | `[NOT PROMISING]` | `6.989` Frobenius orth error, `10.211` det error after 100 steps | No (manifold drift) | $R'^\top R' = I + \eta^2 \Omega^\top\Omega \succ I$ compounds exponentially |
| `FP16-Unscaled-Coord-IPA` | `[NOT PROMISING]` | `100%` (128/128) `inf`/`NaN` at $t_0 = 500\,\text{\AA}$ | No (overflow) | $t_0^2 = 250{,}000 > 65{,}504$ overflows IEEE FP16 before subtraction |

## Reusable Verified Primitives (For Other Problems)
- **`Centroid-Centered Norm-Expanded Online-Softmax IPA`**: Shifting frames by $-\bar{t}$ before $\|u-w\|_2^2 = \|u\|_2^2 + \|w\|_2^2 - 2u^\top w$ preserves exact SE(3) invariance while preventing FP16/BF16 norm overflow and fusing 3D point attention into standard FlashAttention tiles (`protein-diffusion-se3-frame-opt/simulator.py:ipa_fused_flash_sram`, Lean Theorems 1, 3, 7, 8).
- **`Closed-Form Cayley SO(3) Retraction`**: $(I + \tfrac{1}{2}[\omega]_\times)(I - \tfrac{1}{2}[\omega]_\times)^{-1}$ maintains exact $R^\top R = I, \det R = 1$ to `< 6e-15` without iterative SVD/polar decomposition (`simulator.py:cayley_so3`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** `Unfused-Dense-IPA-HBM` — Materializing the `(H, N, N, P, 3)` global 3D displacement tensor in HBM before squared-norm reduction.
  - **`breaks_at`:** $N \ge 512$ residues ($H=12, P=4$): 5D displacement HBM read/write consumes `6*H*N^2*P` elements, capping arithmetic intensity at `2.3 FLOP/B` (`24.4x` slower than fused SRAM at $N=1024$).
  - **`salvage`:** Pairwise squared-distance formula and weighting constants $(w_L, w_C, \gamma_h)$ remain exact as the mathematical specification.
  - **`closeness`:** Only competitive for tiny peptides ($N \le 64$) where the 5D tensor fits inside L2 cache.
- **`kind`:** `false_step`
  - **`strategy`:** `Naive-Euler-SO3-Update` — Updating backbone rotation frames linearly via $R' = R(I + \eta[\omega]_\times)$ without manifold retraction.
  - **`breaks_at`:** Accumulates `6.989` Frobenius orthogonality error and `10.211` determinant error within `100` reverse-diffusion steps at $\eta = 0.08$ (Lean Theorem 6 proves $1 + \eta^2 > 1$ for every nonzero step).
  - **`salvage`:** Tangent-space score vector $\omega \in \mathbb{R}^3$ and skew-symmetric operator $[\omega]_\times$ feed directly into `cayley_so3`.
  - **`closeness`:** Only viable if followed by SVD/polar projection or replaced by Cayley/Rodrigues retraction at every step.
- **`kind`:** `counterexample`
  - **`strategy`:** `FP16-Unscaled-Coord-IPA` — Evaluating norm-expanded IPA in IEEE FP16 without centroid centering.
  - **`breaks_at`:** Global translation $t_0 \ge 256\,\text{\AA}$ ($t_0^2 \ge 65{,}536 > 65{,}504$, witnessed at $t_0 = 500\,\text{\AA}$ with `100%` non-finite norms; Lean Theorem 7).
  - **`salvage`:** Norm-expansion identity itself is exact once translations are centroid-centered or accumulated in FP32.
  - **`closeness`:** Works only when coordinates are guaranteed within $[-100, 100]\,\text{\AA}$ around the origin or accumulated in FP32/BF16.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Fuse backward-pass $\mathrm{SE}(3)$ frame gradients $\partial \mathcal{L}/\partial (R_i, t_i)$ into the same SRAM tile pass without storing attention matrices.
- [ ] Compose `Fused-FlashIPA-SRAM` with block-sparse dynamic cutoff masks for $N > 4096$ multi-chain protein complexes.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Sec 9.4:** `[Empirical Note — Promising]` `Fused-FlashIPA-SRAM` eliminates the 5D `(H,N,N,P,3)` HBM tensor via centroid-centered norm expansion + online softmax (`1.73e-14` parity, `24.4x` B200 speedup at $N=1024$); `LocalFrame-Cayley-BlockSparse-IPA` adds exact Cayley $\mathrm{SO}(3)$ retraction (`5.89e-15` orth error) and `192.6x–384.6x` sparse speedup.
- **Sec 9.4:** `[Empirical Note — Not Promising / Falsified]` Unfused 5D IPA caps AI at `2.3 FLOP/B`; unprojected Euler $\mathrm{SO}(3)$ updates drift to `6.99` orth error in 100 steps; uncentered FP16 norm expansion overflows `100%` at $t_0 = 500\,\text{\AA}$.
