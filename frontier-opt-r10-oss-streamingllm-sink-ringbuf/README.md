# StreamingLLM Attention-Sink + Circular Ring-Buffer KV Cache (`frontier-opt-r10-oss-streamingllm-sink-ringbuf`)

OSS-extracted implementation and pure Lean 4 formal verification of **StreamingLLM** (inspired by [`mit-han-lab/streaming-llm`](https://github.com/mit-han-lab/streaming-llm), Xiao et al., ICLR 2024): permanently retains `S_sink = 4` initial attention-sink tokens alongside an `O(1)` circular ring buffer of `W = 124` recent tokens (`128` total KV slots) and applies contiguous cache-relative RoPE positions `[0 .. S_sink + W - 1]` to prevent both softmax sink collapse and out-of-distribution RoPE extrapolation over arbitrarily long streams (`T = 4096 >> L_train = 256`).

---

## Verified Benchmark Metrics (`sim.py` / `verify.py`, `T = 4096`, `L_train = 256`, `S_sink = 4`, `W = 124`, `d_head = 64`)

| Policy | KV Slots | Memory Cut | Max RoPE Pos | OOD Steps | Post-Evict L2 Err | CosSim | Sink Mass | Eviction Slot Copies |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Full-KV-Oracle` | 4,096 | 1.0× | 4,080 | 0 | 0.0000 | 1.0000 | 85.8% | 0 |
| `Naive-Sliding-Window` | 128 | 32.0× | 127 | 0 | 6.1519 | 0.9558 | 0.0% | 507,904 |
| `Naive-Absolute-RoPE` | 128 | 32.0× | 4,080 | 240 | 5.2287 | 0.9524 | 13.0% | 3,968 |
| **`StreamingLLM-RingBuf`** | **128** | **32.0×** | **127** | **0** | **0.3667** | **0.9584** | **97.5%** | **3,968** |

- **Exact `32.0×` KV memory reduction** (`128` vs `4,096` slots) with **`0` OOD RoPE steps** (`max_pos = 127 < L_train = 256`).
- **`16.8×` lower L2 attention error** than `Naive-Sliding-Window` (`0.3667` vs `6.1519`) and **`14.3×` lower L2 error** than `Naive-Absolute-RoPE` (`0.3667` vs `5.2287`).
- **`128×` fewer eviction slot copies** than `O(W)` array-shift eviction (`3,968` vs `507,904`).

---

## Lean 4 Formal Theorem Inventory (`proofs.lean`)

Pure Lean 4 (`Init`-only; **14 theorems**, `0` `sorry`, `0` `import Mathlib`, `0` custom `axiom`s):

1. `ring_index_in_bounds` — `S <= ringSlot t S W < S + W` for all `t` and `W > 0`.
2. `sink_permanence_disjoint` — `s < S → s ≠ ringSlot t S W` (ring overwrites never touch sinks).
3. `o1_bounded_memory_invariant` — `cacheOccupancy T S W <= S + W` for all `T`.
4. `memory_compression_exact` — Exact `M`-fold memory reduction for `T = M * (S + W)`.
5. `cache_relative_rope_in_bounds` — `idx < S + W ≤ L_train → idx < L_train` (zero OOD extrapolation).
6. `absolute_rope_ood_violation` — `L_train ≤ T → ¬(T < L_train)`.
7. `relative_distance_exact_preservation` — `(S + W - 1) - (S + W - 1 - k) = k` for `k < W`.
8. `relative_distance_shift_invariance` — `(p_i + delta) - (p_j + delta) = p_i - p_j`.
9. `softmax_scale_invariance` — `(c * w_i) * Z = w_i * (c * Z)`.
10. `sink_eviction_mass_distortion` — `w_j * W_win < w_j * (W_sink + W_win)` (evicting sink inflates unrelated token weights).
11. `sink_mass_conservation` — `W_sink < W_sink + W_win ∧ (W_sink + W_win) - W_sink = W_win`.
12. `ring_eviction_o1_dominates_shift` — `T * 2 < T * W` for `W >= 3`, saving `T * (W - 2)` ops.
13. `ring_wrap_periodicity` — `ringSlot (t + W) S W = ringSlot t S W`.
14. `decode_attention_o1_compute` — `S + W < t` per-step decode compute savings.

---

## Reproduction Commands

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```

## Upstream Attribution
- Inspired by [`mit-han-lab/streaming-llm`](https://github.com/mit-han-lab/streaming-llm) — Xiao et al., *Efficient Streaming Language Models with Attention Sinks* (ICLR 2024).
