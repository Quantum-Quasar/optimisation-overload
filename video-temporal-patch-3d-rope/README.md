# `video-temporal-patch-3d-rope`

Factorized 3D spatiotemporal RoPE + adaptive temporal-stride tubelet patching for **1-hour video understanding within 80 GB HBM**.

## Algorithms & Baselines
- **Novel Algorithm 1 (`Factorized3DRoPE-FixedTubelet`)**: Exact orthogonal `(d_t, d_h, d_w)` 3D RoPE + `4x2x2` spatiotemporal tubelets (`16x` token compression), fitting 1-hour 1fps–2fps video into `43.7–55.5 GB <= 80 GB` HBM.
- **Novel Algorithm 2 (`AdaptiveStride-Tubelet-3DRoPE`)**: Motion-saliency adaptive temporal stride (`stride=2` on active motion, `stride=16` on static scenes) + physical-timestamp 3D RoPE, fitting 1-hour video in `35–58 GB <= 80 GB` HBM with `>= 95%` burst-event recall and `0.0s` temporal distortion.
- **Dead End D1 (`Naive1DRoPE-PerFrame-2D`)**: `256` tokens/frame blows past 80 GB HBM (`> 219–407 GB`, OOM).
- **Dead End D2 (`UniformCoarse-12s-Subsample`)**: Misses `> 60%` of 2-second burst events (`event_recall < 0.40`).
- **Dead End D3 (`NonFactorized-1DIndex-Adaptive`)**: Sequential 1D indices on adaptive tubelets distort physical time by `> 30s` MAE.

## Reproduction
```bash
python3 video-temporal-patch-3d-rope/verify.py
pytest -q video-temporal-patch-3d-rope/
/usr/bin/lean video-temporal-patch-3d-rope/proofs.lean
```
