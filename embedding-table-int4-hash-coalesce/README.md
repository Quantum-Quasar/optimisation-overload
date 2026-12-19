# `embedding-table-int4-hash-coalesce`

Warp-coalesced INT4/FP4 large embedding-table lookup and frequency-sorted hot-row L2 caching for 100B+ DLRM/RecSys and 500K-vocab LLMs.

## Pathways Evaluated
1. **Novel Algorithm 1 — `WarpCoalesced-INT4-PackGather`**: Packs 2 INT4 nibbles/byte + per-row FP16 scale/zp aligned to 128B sectors with 32-thread warp-collaborative coalesced loads (`< 1e-13` exact dequantization parity, `~3.8x` footprint compression).
2. **Novel Algorithm 2 — `FreqSorted-HotRow-L2Pin-Hybrid`**: Remaps top-$K_{\text{hot}}$ Zipfian rows into an exact L2-pinned FP16 slab and stores the cold tail in warp-coalesced INT4 (`>= 15.0x` faster than D1, `>= 2.5x` faster than D2, `>= 2.0x` lower weighted quantization error than D2).
3. **Dead End D1 — `Uncoalesced-FP16-ThreadPerRow`**: 1 thread/row causes 128B cache-line over-fetch amplification + full FP16 storage (`>= 15.0x` slower).
4. **Dead End D2 — `Uniform-INT4-NoHotCache`**: Uniformly quantizes hot rows to INT4 without L2 pinning (`>= 2.0x` worse weighted error, `>= 2.5x` slower).
5. **Dead End D3 — `RandomHash-Bucket-Collision`**: Lossy modulo hashing into $N/4$ buckets without collision resolution destroys accuracy (`> 0.5` relative L2 error).

## Reproduction
```bash
python3 embedding-table-int4-hash-coalesce/verify.py
pytest -q embedding-table-int4-hash-coalesce/
/usr/bin/lean embedding-table-int4-hash-coalesce/proofs.lean
```
