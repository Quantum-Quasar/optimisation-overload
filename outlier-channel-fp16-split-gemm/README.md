# Mixed-Precision Outlier-Channel Split GEMM (99% INT4/FP4 + 1% FP16) with Fused Epilogue

Isolates systematic outlier channels in FP16 while keeping 98%–99% of weights in INT4/FP4, using offline contiguous column permutation and fused warp-level register epilogue merge.

## Pathways Tested
- **Novel Algorithm 1 (`Split99-INT4-1-FP16-FusedEpilogue`)**: Fixed 99% INT4 + 1% FP16 contiguous split with fused warp-level epilogue merge (`4.12 bpw`).
- **Novel Algorithm 2 (`Dynamic-Knee-FP4-FP16-FusedMerge`)**: Adaptive MAD knee-point outlier detector (`0.5%–2.5%` FP16) + FP4-E2M1 inliers with fused epilogue merge.
- **Dead End D1 (`Uniform-INT4-NoSplit`)**: 100% INT4 quantization.
- **Dead End D2 (`Unfused-TwoKernel-HBM-Merge`)**: Separate INT4 and FP16 GEMMs paying $3\times$ output HBM traffic.
- **Dead End D3 (`Unaligned-ScatterGather-Outliers`)**: Non-permuted scatter/gather causing $16\times$ 32-byte sector amplification.

## Reproduction
```bash
python3 outlier-channel-fp16-split-gemm/verify.py
pytest -q outlier-channel-fp16-split-gemm/
/usr/bin/lean outlier-channel-fp16-split-gemm/proofs.lean
```
