# `cross-attention-encoder-kv-reuse`

Encoder-output cross-attention KV precomputation and spatial-tile SRAM reuse for high-resolution VLM, Whisper, and Flamingo multi-turn decoding.

## Pathways Evaluated
1. **Novel Algorithm 1 — `Precomp-Static-CrossKV-Cache`**: Precomputes $K_{\text{enc}}, V_{\text{enc}}$ exactly once at prefill and pins them across all $M \cdot T_{\text{dec}}$ multi-turn decode steps (`< 1e-12` FP64 parity).
2. **Novel Algorithm 2 — `SpatialTile-SRAM-BatchQ-Reuse`**: Loads each spatial tile of $(K_{\text{enc}}, V_{\text{enc}})$ once into SRAM and evaluates exact online-softmax cross-attention across an entire $B_q$ query block (`>= 4.0x` faster than D1, `>= 3.0x` faster than D2, `< 1e-12` FP64 parity).
3. **Dead End D1 — `Recompute-CrossKV-PerStep`**: Reprojects $H_{\text{enc}} W_K, H_{\text{enc}} W_V$ every decode step (`>= 4.0x` slower).
4. **Dead End D2 — `Unbatched-SingleQ-StreamKV`**: Streams the full cross-KV tensor from HBM separately for each query in $B_q$ (`>= 3.0x` slower).
5. **Dead End D3 — `Lossy-Spatial-2x2-Pool-KV`**: 2x2 average-pools encoder KV to shrink HBM traffic, breaking fine-grained spatial OCR accuracy (`> 0.05` L-inf error).

## Reproduction
```bash
python3 cross-attention-encoder-kv-reuse/verify.py
pytest -q cross-attention-encoder-kv-reuse/
/usr/bin/lean cross-attention-encoder-kv-reuse/proofs.lean
```
