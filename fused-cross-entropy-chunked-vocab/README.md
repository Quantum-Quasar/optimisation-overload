# Fused Cross-Entropy with Chunked Vocabulary (`fused-cross-entropy-chunked-vocab`)

## Problem Statement
Modern frontier LLMs use 128K–512K vocabularies. Materializing full `[B, T, V]` FP32 logits and softmax probabilities requires `8 * N * V` bytes (`68.7 GB` at `N = 32768, V = 262144` and `137.4 GB` at `V = 524288`), immediately hitting the 80 GB H100 HBM OOM wall and burning `16 * N * V` bytes of HBM traffic.

## Pathways Tested
- **Novel Alg 1 (`Online-ChunkLSE-FusedBwd`):** Streams `[C_T, C_V]` (`1024 x 4096`) tiles in SRAM/L2 with online LogSumExp and exact recomputed backward. Reduces peak logit HBM to `16.9 MB` (`> 4000x` reduction) with `< 1e-13` FP64 parity.
- **Novel Alg 2 (`Online-SinglePass-dH-SplitK`):** Adds TMA double-buffering (`33.7 MB` workspace) and contention-free Split-K `dW` accumulation, achieving `1.7x–2.3x` faster fwd+bwd than D1 and `> 4x` faster than D3.
- **Dead End D1 (`Naive-FP32-Logits-HBM`):** OOMs on 80 GB HBM at `N = 32768, V >= 256K`.
- **Dead End D2 (`TwoPass-BF16-Logits-HBM`):** Still OOMs at large `N * V` and suffers `> 1e-4` loss/gradient drift under `±12σ` outlier logits.
- **Dead End D3 (`Naive-Unchunked-Vocab-Atomic-dW`):** Token-only chunking with atomic HBM `dW` writes causes `2 * T_tiles` write amplification and L2 contention (`> 4x` slower).

## Reproduction
```bash
python3 fused-cross-entropy-chunked-vocab/verify.py
pytest -q fused-cross-entropy-chunked-vocab/
/usr/bin/lean fused-cross-entropy-chunked-vocab/proofs.lean
```
