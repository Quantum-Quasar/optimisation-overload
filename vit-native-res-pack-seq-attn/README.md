# `vit-native-res-pack-seq-attn` — NaViT Native-Resolution Patch Packing & Block-Diagonal Attention

## Problem Statement
Vision Transformers processing heterogeneous real-world images (wide web banners, tall OCR documents, thumbnails, and high-res photos) face a painful dilemma under fixed-shape batching: either force square resizing (destroying aspect ratios by `2x–4x`) or pad every sequence to $N_{\max}$ (wasting `>60%` of quadratic attention FLOPs on pad tokens).

This lab evaluates **native-resolution aspect-preserving patch packing** with **exact block-diagonal attention** against three falsified baselines:
- **Novel Algorithm 1 (`NaViT-FFD-BlockDiagAttn`):** First-Fit Decreasing (FFD) native-resolution sequence packing into fixed-capacity buckets + exact block-diagonal attention masking (`<1e-13` FP64 L2 parity, `1.0x` aspect distortion).
- **Novel Algorithm 2 (`NaViT-QuadBalanced-Pack`):** Quadratic-work-balanced packing that preserves minimum FFD pack count while assigning images to the feasible pack with minimum accumulated $\sum n_i^2$, eliminating GPU/rank straggler skew.
- **Dead End D1 (`FixedPad-MaxSeq-Batch`):** Pads all sequences to $N_{\max}$ (`0%` FLOPs reduction; `>=2.0x` aspect distortion under fixed square resize).
- **Dead End D2 (`Unmasked-Concat-Pack`):** Concatenates sequences without block-diagonal masking (`L2 error > 1.0` from cross-image leakage).
- **Dead End D3 (`NaiveFIFO-OnlinePack`):** Packs sequences in arrival order (`>20%` padding fragmentation vs `<10%` for FFD).

## Reproduction Commands
```bash
/usr/bin/lean vit-native-res-pack-seq-attn/proofs.lean
python3 vit-native-res-pack-seq-attn/verify.py
pytest -q vit-native-res-pack-seq-attn/
```
