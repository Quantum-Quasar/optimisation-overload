# `sliding-window-sink-ring-buffer`

Circular ring-buffer KV allocation for sliding-window + attention-sink layers (Mistral, Gemma-2, StreamingLLM, hybrid SWA LLMs) eliminating `memmove` copies and bounding KV memory at $O(W)$.

## Pathways Evaluated
1. **Novel Algorithm 1 — `SplitRing-SinkWindow-KV`**: Pins sinks in $[0, S)$ and indexes the sliding window via `S + ((t - S) % W)` in $[S, S + W)$. Zero copy bytes per step, constant $(S + W)$-slot footprint, `< 1e-12` FP64 parity.
2. **Novel Algorithm 2 — `PowerOfTwo-Bitmask-RingFlash`**: Bitmask indexing `S + ((t - S) & (W - 1))` paired with contiguous three-slice online-softmax FlashAttention (`[0, S)`, `[S+head, S+W)`, `[S, S+head)`) and absolute-RoPE key storage requiring zero re-rotation.
3. **Dead End D1 — `Contiguous-Memmove-Shift`**: Shifts $W - 1$ KV tokens left every decode step (`>= 2.0x` slower, $O(T \cdot W)$ copy traffic).
4. **Dead End D2 — `Unbounded-FullKV-Mask`**: Allocates full $O(T)$ KV cache and masks outside $S + W$ (`7.9x–16.0x` memory blowup at 32K–128K).
5. **Dead End D3 — `Naive-Ring-Without-Sinks`**: Overwrites initial sink tokens `[0, S)` once $t \ge W$, causing `> 0.1` attention output collapse.

## Reproduction
```bash
python3 sliding-window-sink-ring-buffer/verify.py
pytest -q sliding-window-sink-ring-buffer/
/usr/bin/lean sliding-window-sink-ring-buffer/proofs.lean
```
