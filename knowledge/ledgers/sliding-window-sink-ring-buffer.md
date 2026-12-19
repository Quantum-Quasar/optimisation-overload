# Ledger: Circular Ring-Buffer KV Allocation for Sliding-Window + Attention-Sink Layers
- **Directory:** `sliding-window-sink-ring-buffer/`
- **Audit Section(s):** `Wave 57 — Circular Ring-Buffer KV Allocation for Sliding-Window + Attention-Sink Layers`
- **Verification Contract:** `python3 sliding-window-sink-ring-buffer/verify.py` (`PASS`), `/usr/bin/lean sliding-window-sink-ring-buffer/proofs.lean` (`PASS`), `pytest -q sliding-window-sink-ring-buffer/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 57 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`SplitRing-SinkWindow-KV`** | `[PROMISING]` | `0 B/step` copy traffic, constant `(S+W)` slot footprint (`7.9x–16.0x` smaller than 32K–128K full KV), `< 1e-12` FP64 parity. | Exact (`< 1e-12` FP64) | Works for arbitrary integer window `W`; small modulo overhead vs bitmask |
| **`PowerOfTwo-Bitmask-RingFlash`** | `[PROMISING]` | Bitmask indexing + contiguous 3-slice online-softmax FlashAttention delivers `>= 2.0x` decode speedup over D1 with `0 B` copies and `< 1e-12` parity. | Exact (`< 1e-12` FP64) | Requires power-of-two window `W = 2^k` |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving sink disjointness, active-window injectivity, and `>15x` 128K footprint bound. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Contiguous-Memmove-Shift`** | `[NOT PROMISING]` | Copies `2*(W-1)*B_tok` HBM bytes/step (`O(T*W)` total); `>= 2.0x` slower than `PowerOfTwo-Bitmask-RingFlash`. | Exact | HBM bandwidth bottleneck from per-step shifting |
| **Dead End D2: `Unbounded-FullKV-Mask`** | `[NOT PROMISING]` | `O(T)` memory footprint is `7.9x–16.0x` larger than ring buffer at `T = 32K–128K` with extra mask-scan overhead. | Exact | Wastes HBM capacity on permanently masked tokens |
| **Dead End D3: `Naive-Ring-Without-Sinks`** | `[NOT PROMISING]` | Overwrites sink tokens `[0, S)` once `t >= W`, causing `> 0.1` L-inf output collapse. | Lossy (breaks sinks) | Attention-sink logit mass cannot be evicted |

## Reusable Verified Primitives (For Other Problems)
- **`splitring_sink_window_kv_fp64`** & **`power_of_two_bitmask_ringflash_fp64`** (`sliding-window-sink-ring-buffer/simulator.py`): Exact FP64 sink-pinned circular ring-buffer attention with RoPE (`< 1e-12` parity, 0 copies).
- **Lean 4.36.0 Ring-Injectivity & Bounds Theorems (`sliding-window-sink-ring-buffer/proofs.lean`)**: 10 zero-dependency theorems including `ring_slot_injective_within_window` and `ring_slot_disjoint_from_sink`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D1 — Maintain contiguous `[0, S+W)` layout by shifting `W-1` KV tokens left via `memmove` on every decode step.
  - **`breaks_at`:** `W >= 512` (at `W = 4096`, shifts `8190 * B_tok` extra HBM bytes/step, making decode `>= 2.0x` slower).
  - **`salvage`:** Contiguous memory layout for single-segment attention is desirable, but should be achieved via 2-segment ring slicing rather than copying.
  - **`closeness`:** Replace `memmove` with circular ring indexing + 3-slice online-softmax merge.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D2 — Allocate full `O(T)` KV cache and mask out evicted tokens in attention.
  - **`breaks_at`:** `T > S + W` (at `T = 131072, W = 8192`, consumes `15.98x` more HBM than ring buffer and triggers OOM at high batch sizes).
  - **`salvage`:** Useful only as a golden verification reference when `T` is small.
  - **`closeness`:** Bound physical allocation to `S + W` slots via ring-buffer recycling.
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D3 — Use a plain size-`W` circular ring buffer without pinning initial attention sinks `[0, S)`.
  - **`breaks_at`:** Step `t = W` (first overwrite of slot `0`), producing `> 0.1` L-inf output error when initial sink keys dominate softmax mass.
  - **`salvage`:** Circular wraparound indexing works cleanly once `[0, S)` is pinned outside the ring.
  - **`closeness`:** Partition buffer into static `[0, S)` sink prefix and circular `[S, S+W)` window ring.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `PowerOfTwo-Bitmask-RingFlash` with FP8/INT4 KV quantization for ultra-high-batch hybrid SWA serving.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 57 (Sliding-Window Sink Ring Buffer):** `[Empirical Note — Promising]` `SplitRing-SinkWindow-KV` and `PowerOfTwo-Bitmask-RingFlash` eliminate 100% of KV shift-copies (`0 B/step`), bound KV footprint at `O(S+W)` (`7.9x–16.0x` smaller at 32K–128K), and achieve `>= 2.0x` speedup over memmove-shift with `< 1e-12` FP64 parity and `10` Lean 4.36.0 proofs (`sliding-window-sink-ring-buffer/`).
- **Wave 57:** `[Empirical Note — Not Promising / Falsified]` Contiguous memmove-shift (`>= 2.0x` slower), unbounded masked KV (`>15x` HBM blowup at 128K), and sinkless ring buffers (`>0.1` output collapse) are falsified (`sliding-window-sink-ring-buffer/`).
