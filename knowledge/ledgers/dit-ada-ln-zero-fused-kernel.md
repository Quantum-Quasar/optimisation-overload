# Ledger: DiT Adaptive LayerNorm-Zero Modulation Fusion & Timestep-Cache Reuse
- **Directory:** `dit-ada-ln-zero-fused-kernel/`
- **Audit Section(s):** `Wave 79 — DiT Adaptive LayerNorm-Zero Modulation Fusion & Timestep-Cache Reuse`
- **Verification Contract:** `python3 dit-ada-ln-zero-fused-kernel/verify.py` (`PASS`), `/usr/bin/lean dit-ada-ln-zero-fused-kernel/proofs.lean` (`PASS`), `pytest -q dit-ada-ln-zero-fused-kernel/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 79 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`AdaLNZero-FusedSinglePass`** | `[PROMISING]` | Exact `3.0x` AdaLN HBM traffic reduction (`2*N*D` vs `6*N*D`) with `<1e-13` FP64 relative L2 parity. | Exact (`<1e-13` FP64) | Still recomputes modulation MLP at every denoising step |
| **`AdaLNZero-Fused-TimestepCache`** | `[PROMISING]` | `3.0x` HBM reduction + `>=50%` modulation-MLP FLOPs savings across 50 steps with certified Lipschitz error `<0.02` (`<1e-13` at $\tau=0$). | Bounded (exact at $\tau=0$) | Automatically falls back to recomputation on high-curvature early/late steps |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving exact `3x` HBM savings, `1024x` broadcast-first blowup, and `>=50%` cache savings. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Unfused-Eager-AdaLN`** | `[NOT PROMISING]` | `1.0x` HBM baseline (`3x` unnecessary HBM traffic). | Exact baseline | Materializes intermediate normalized and scaled tensors to HBM |
| **Dead End D2: `Static-FixedStride8-ModReuse`** | `[NOT PROMISING]` | Suffers `>0.15` relative L2 drift (`>10x` worse than guarded caching) on rapid early/late transitions. | Lossy (unbounded) | Fixed stride ignores spikes in $\|\Delta c(t)\|_2$ |
| **Dead End D3: `PerToken-ModMLP-BroadcastFirst`** | `[NOT PROMISING]` | Inflates modulation-MLP FLOPs by exact factor `N` (`256x–1024x` waste). | Exact | Projects identical conditioning vector redundantly per spatial token |

## Reusable Verified Primitives (For Other Problems)
- **`_fused_adaln_block` + Lipschitz timestep cache guard** (`dit-ada-ln-zero-fused-kernel/simulator.py`): Single-pass AdaLN-Zero + certified spectral-norm drift bound `L_proj * ||dc||_2 * (||ln_x||_F + sqrt(N)) / ||h||_F`.
- **Lean 4.36.0 AdaLN Fusion Theorems (`dit-ada-ln-zero-fused-kernel/proofs.lean`)**: 10 zero-dependency theorems (`fused_hbm_exact_3x_reduction`, `broadcast_first_1024x_blowup_concrete`, `timestep_cache_at_least_50pct_savings`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D2 — Blindly reuse AdaLN modulation vectors $(\gamma, \beta, \alpha)$ every 8 denoising steps without checking conditioning drift.
  - **`breaks_at`:** Early ($u \in [0, 0.15]$) and late ($u \in [0.85, 1.0]$) noise-schedule transitions where $\|\Delta c(t)\|_2$ spikes cause `>0.15` relative L2 hidden-state drift (`>10x` worse than Lipschitz-guarded caching).
  - **`salvage`:** Mid-schedule plateaus ($u \in [0.2, 0.8]$) safely support high reuse rates.
  - **`closeness`:** Gate cache reuse on relative conditioning drift `||dc|| / ||c|| <= 0.015` (`AdaLNZero-Fused-TimestepCache`).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D3 — Broadcast timestep+class conditioning `c` to `[B, N, D]` before applying the `D -> 6D` AdaLN linear layer.
  - **`breaks_at`:** At $N = 1024$ tokens (DiT-XL/2), modulation MLP FLOPs blow up by `1024x` (proven in `broadcast_first_1024x_blowup_concrete`).
  - **`salvage`:** Linear projection is identical across tokens; project `[B, D] -> [B, 6D]` once and broadcast in registers.
  - **`closeness`:** Move broadcast inside the fused AdaLN kernel (`AdaLNZero-FusedSinglePass`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `AdaLNZero-Fused-TimestepCache` with `TaylorReuse-DiT-Cache` (`dit-video-cache-taylor-reuse/`) for video diffusion transformers.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 79 (DiT AdaLN-Zero Fusion & Timestep Cache):** `[Empirical Note — Promising]` `AdaLNZero-FusedSinglePass` and `AdaLNZero-Fused-TimestepCache` achieve exact `3.0x` AdaLN HBM reduction (`<1e-13` FP64 parity) plus `>=50%` modulation-MLP FLOPs savings with certified Lipschitz error `<0.02` and `10` Lean 4.36.0 proofs (`dit-ada-ln-zero-fused-kernel/`).
- **Wave 79:** `[Empirical Note — Not Promising / Falsified]` Unguarded fixed-stride-8 modulation reuse (`>0.15` drift), unfused eager AdaLN (`3x` HBM waste), and broadcast-first modulation MLPs (`256x–1024x` FLOPs blowup) are falsified (`dit-ada-ln-zero-fused-kernel/`).
