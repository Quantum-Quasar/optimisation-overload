# `dit-ada-ln-zero-fused-kernel` — DiT Adaptive LayerNorm-Zero Modulation Fusion & Timestep-Cache Reuse

## Problem Statement
Diffusion Transformers (DiT, SD3, Flux) apply Adaptive LayerNorm-Zero (AdaLN-Zero) twice per block across 12–28+ blocks and 50+ denoising steps. Unfused eager execution materializes intermediate normalized/scaled tensors in HBM (`3.0x` bandwidth waste), while recomputing the $D \to 6D$ modulation MLP on every denoising step ignores smooth mid-schedule conditioning plateaus.

This lab evaluates:
- **Novel Algorithm 1 (`AdaLNZero-FusedSinglePass`):** Single-pass fused AdaLN-Zero + gated residual epilogue (`3.0x` exact HBM traffic reduction, `<1e-13` FP64 parity).
- **Novel Algorithm 2 (`AdaLNZero-Fused-TimestepCache`):** Combines single-pass fusion with Lipschitz-guarded timestep modulation caching (`3.0x` HBM reduction + `>=50%` modulation-MLP FLOPs savings, certified `<0.02` max relative L2 error, `<1e-13` at $\tau=0$).
- **Dead End D1 (`Unfused-Eager-AdaLN`):** `1.0x` baseline (`3x` HBM waste).
- **Dead End D2 (`Static-FixedStride8-ModReuse`):** Blind fixed-stride caching without curvature guard (`>0.15` relative L2 drift at sharp noise transitions).
- **Dead End D3 (`PerToken-ModMLP-BroadcastFirst`):** Broadcasts $c$ to $[B, N, D]$ before projection (`256x–1024x` FLOPs blowup).

## Reproduction Commands
```bash
/usr/bin/lean dit-ada-ln-zero-fused-kernel/proofs.lean
python3 dit-ada-ln-zero-fused-kernel/verify.py
pytest -q dit-ada-ln-zero-fused-kernel/
```
