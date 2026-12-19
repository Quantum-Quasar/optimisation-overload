# Formal XOR-Swizzle Shared-Memory Address Permutation Synthesis

Synthesizes and formally proves `0`-way bank-conflict XOR-swizzle permutations (`SWIZZLE_32B/64B/128B` and multi-stride GF(2) non-power-of-2 swizzles) across BF16, FP8, and FP4 Hopper/Blackwell SMEM tile layouts.

## Pathways Tested
- **Novel Algorithm 1 (`Canonical-XOR-Swizzle-Synth`)**: Synthesizes exact Hopper/CuTe `Swizzle<B, M=4, S=3>` permutations achieving `1`-way (`0` conflicts) on all power-of-2 BF16/FP8/FP4 tiles with `0%` SMEM padding overhead and `0` roundtrip mismatches.
- **Novel Algorithm 2 (`MultiStride-GF2-RankSwizzle`)**: Generalizes XOR swizzling to arbitrary non-power-of-2 strides (e.g. `96B` FP4 tiles), achieving `1`-way (`0` conflicts), `0` collisions, `0%` padding, and `2x–8x` higher effective SMEM bandwidth than D1.
- **Dead End D1 (`D1-Naive-RowMajor-NoSwizzle`)**: Unpermuted row-major layout suffers `2`-way to `8`-way bank conflicts on `ldmatrix` column loads (`12.5%–50%` effective SMEM bandwidth).
- **Dead End D2 (`D2-Static-Padding-Plus16B-WastedSMEM`)**: Classic `+16B` padding wastes `12.5%–25%` SMEM and breaks 128-byte Hopper/Blackwell TMA alignment.
- **Dead End D3 (`D3-Naive-RowXorCol-MisalignedBits`)**: Byte-level XOR (`M=0`) breaks 16-byte vector alignment required by `ldmatrix` / `stmatrix`.

## Reproduction
```bash
python3 shared-mem-swizzle-xor-bankfree/verify.py
/usr/bin/lean shared-mem-swizzle-xor-bankfree/proofs.lean
pytest -q shared-mem-swizzle-xor-bankfree/
```
