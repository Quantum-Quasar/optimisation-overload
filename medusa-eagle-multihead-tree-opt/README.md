# `medusa-eagle-multihead-tree-opt`

**Wave 33 Research Lab:** Optimal multi-head / EAGLE-3 feature-draft tree topology & batch-size roofline-aware dynamic draft-depth controller.

## Problem Statement
Speculative tree decoding (Medusa, EAGLE-3) yields 3–4x decode speedups at batch size $B = 1$ where GPUs are HBM-bandwidth bound, but static large draft trees ($M = 64$) collapse below pure autoregressive (AR) throughput once batch size crosses the compute roofline ridge. Moreover, symmetric $k$-ary trees waste verification slots on low-probability deep branches, and independent unconditioned heads degrade super-exponentially with depth.

## Pathways Tested
1. **`Eagle3-Roofline-OptTree` (`[PROMISING]`):** Exact globally optimal max-heap prefix-product tree builder + exact lossless speculative verification (`max TVD = 2.131e-16`). At $M = 32, D = 6$, achieves $E[\tau] = 4.2225$ vs `3.3322` (`+26.72%`) for `Uniform-Complete-kAry-Tree` and `3.0474` (`+38.56%`) for `Naive-Independent-Head-Draft`.
2. **`Roofline-DynDepth-Ctrl` (`[PROMISING]`):** Dynamic $(M^*, D^*)$ roofline controller on NVIDIA B200 (70B FP8, $L = 4096$). Contracts $M^*$ smoothly from `64` ($B = 1$, `4.01x` AR) to `12` ($B = 32$, `3.37x` AR), `4` ($B = 128..256$, `2.94x–2.97x` AR, `5.52x–6.49x` vs `Static-FullTree-HighBatch`), and falls back cleanly to $M^* = 0$ (pure AR) in the deep compute-bound regime ($B = 512, L = 256$). On H100: `4.19x` AR at $B = 1$ and `5.35x` vs `Static-FullTree-HighBatch` at $B = 128$.
3. **`Static-FullTree-HighBatch` (`[NOT PROMISING]`):** Fixed $M = 64, D = 6$ regresses below AR by $B = 32$ (`0.98x`), falling to `0.53x` AR at $B = 128$ and `0.46x` AR at $B = 256$ on B200 (`0.56x` AR at $B = 128$ on H100).
4. **`Uniform-Complete-kAry-Tree` (`[NOT PROMISING]`):** Symmetric $k = 3$ tree wastes budget on low-probability sibling branches (`E[tau] = 3.3322` vs `4.2225` at $M = 32$).
5. **`Naive-Independent-Head-Draft` (`[NOT PROMISING]`):** Unconditioned independent heads drop to `E[tau] = 3.0474` at $M = 32$.

## Reproduction
```bash
/usr/bin/lean medusa-eagle-multihead-tree-opt/proofs.lean
python3 medusa-eagle-multihead-tree-opt/verify.py
pytest -q medusa-eagle-multihead-tree-opt/
```
