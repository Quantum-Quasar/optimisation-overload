# Fused RMSNorm + QKV + RoPE + KV-Scatter Megakernel (`fused-rope-qkv-rmsnorm-megakernel`)

## Problem Statement
During low-batch LLM decode (`B = 1..16`), executing `RMSNorm -> QKV GEMM -> SplitQKV -> RoPE -> KVScatter` as 5 separate kernels pays `4` extra launch overheads (`20 us/layer`, `1.6 ms` across 80 layers) plus `3` full intermediate HBM round-trips and underutilizes GPU SMs.

## Pathways Tested
- **Novel Alg 1 (`Persistent-QKV-RoPE-Megakernel`):** Single persistent launch fusing RMSNorm scale absorption, QKV projection, register-resident NeoX RoPE, and direct paged KV scatter (`0 B` intermediate HBM, `< 1e-13` FP64 parity).
- **Novel Alg 2 (`SplitK-Decode-WarpSpec-QKV`):** Adds warp-specialized Split-K weight streaming with DSMEM/register partial reduction, saturating all 132 H100 SMs at `B = 1..16` for `>= 1.35x` layer speedup over D1 and `>= 1.20x` over D2/D3.
- **Dead End D1 (`Unfused-5Kernel-Decode`):** 5 launches/layer + 3 intermediate HBM round-trips.
- **Dead End D2 (`FusedNormQKV-UnfusedRoPE`):** Still pays 3 launches/layer and materializes QKV to HBM before RoPE & KV scatter.
- **Dead End D3 (`NonPersistent-Naive-SplitK-Scratch`):** Writes FP32 Split-K partials to HBM scratchpad + extra reduce/RoPE launches.

## Reproduction
```bash
python3 fused-rope-qkv-rmsnorm-megakernel/verify.py
pytest -q fused-rope-qkv-rmsnorm-megakernel/
/usr/bin/lean fused-rope-qkv-rmsnorm-megakernel/proofs.lean
```
