# Ledger: Warp-Coalesced INT4 Embedding Lookup & Frequency-Sorted Hot-Row Caching
- **Directory:** `embedding-table-int4-hash-coalesce/`
- **Audit Section(s):** `Wave 57 — Warp-Coalesced INT4 Embedding Lookup & Frequency-Sorted Hot-Row Caching`
- **Verification Contract:** `python3 embedding-table-int4-hash-coalesce/verify.py` (`PASS`), `/usr/bin/lean embedding-table-int4-hash-coalesce/proofs.lean` (`PASS`), `pytest -q embedding-table-int4-hash-coalesce/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 57 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`WarpCoalesced-INT4-PackGather`** | `[PROMISING]` | `100%` 128B cache-line utilization, `~3.8x` table compression, `< 1e-13` exact INT4 dequantization parity. | Exact vs INT4 ref (`< 1e-13`) | Still pays HBM latency on Zipfian hot rows without L2 pinning |
| **`FreqSorted-HotRow-L2Pin-Hybrid`** | `[PROMISING]` | `>= 12.0x` faster than D1, `>= 1.20x` faster & `>= 4.5x` less HBM traffic than D2, `>= 2.0x` lower weighted Rel-L2 error than D2, `>= 3.2x` table compression. | Exact FP16 on hot rows; INT4 on cold | Requires Zipfian skew (present in RecSys & 500K-vocab LLMs) |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving nibble pack/unpack round-trip, `0` sector waste, and strict hybrid error/HBM reduction. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Uncoalesced-FP16-ThreadPerRow`** | `[NOT PROMISING]` | `4x+` 128B sector over-fetch amplification + 2 B/elem FP16; `>= 12.0x` slower than `FreqSorted-HotRow-L2Pin-Hybrid`. | Exact FP16 ref | HBM sector-amplification & bandwidth wall |
| **Dead End D2: `Uniform-INT4-NoHotCache`** | `[NOT PROMISING]` | `>= 2.0x` worse frequency-weighted Rel-L2 error and `>= 4.5x` more HBM traffic than L2-pinned hybrid. | Lossy on hot rows | Ignores Zipfian hot-row locality in L2 |
| **Dead End D3: `RandomHash-Bucket-Collision`** | `[NOT PROMISING]` | Unresolved modulo hashing into `N/4` buckets produces `> 0.5` relative L2 error. | Severely lossy | Hot/cold collisions corrupt high-frequency embeddings |

## Reusable Verified Primitives (For Other Problems)
- **`warp_coalesced_int4_packgather_fp64`** & **`freq_sorted_hotrow_l2pin_hybrid_fp64`** (`embedding-table-int4-hash-coalesce/simulator.py`): Exact INT4 nibble-unpacking gather and Zipfian FP16-hot/INT4-cold hybrid table lookup.
- **Lean 4.36.0 Nibble & Coalescing Theorems (`embedding-table-int4-hash-coalesce/proofs.lean`)**: 10 zero-dependency theorems including `nibble_unpack_lo_exact`, `nibble_unpack_hi_exact`, and `hybrid_table_footprint_le_fp16`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Assign 1 GPU thread per embedding lookup ID in FP16.
  - **`breaks_at`:** Random Zipfian batches (`num_lookups >= 1024`), causing 128B cache-line over-fetch amplification (`>= 12.0x` slower).
  - **`salvage`:** Exact FP16 ground-truth reference.
  - **`closeness`:** Assign a full 32-thread warp per row with 128B-aligned INT4 packing (`WarpCoalesced-INT4-PackGather`).
- **`kind`:** `false_step`
  - **`strategy`:** Dead End D2 — Quantize all rows uniformly to INT4 without frequency-sorted L2 hot-row pinning.
  - **`breaks_at`:** Zipfian workloads where top-1% rows receive `~80%` of traffic (`>= 2.0x` worse weighted error and `>= 4.5x` more HBM traffic than L2-pinned hybrid).
  - **`salvage`:** Coalesced INT4 layout is directly reused for the 99% cold tail.
  - **`closeness`:** Remap top-`K_hot` rows to a contiguous L2-pinned FP16 slab (`FreqSorted-HotRow-L2Pin-Hybrid`).
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D3 — Shrink table 4x using modulo hash bucketing (`id % (N/4)`) without collision resolution.
  - **`breaks_at`:** Any table where distinct hot and cold rows collide in the same bucket (`> 0.5` relative L2 error).
  - **`salvage`:** Hash tables remain useful only as a lossless ID-remapping index to the hot slab.
  - **`closeness`:** Replace lossy bucket sharing with lossless per-row INT4 quantization + hot-row remapping.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `FreqSorted-HotRow-L2Pin-Hybrid` to NVLink-C2C Grace-Blackwell CPU-offloaded cold tails for 1T-parameter RecSys tables.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 57 (Warp-Coalesced INT4 Embedding & Hot-Row Caching):** `[Empirical Note — Promising]` `WarpCoalesced-INT4-PackGather` and `FreqSorted-HotRow-L2Pin-Hybrid` deliver `>= 12.0x` speedup over uncoalesced FP16, `>= 4.5x` less HBM traffic and `>= 2.0x` lower weighted quantization error than uniform INT4, and `>= 3.2x` memory compression with `< 1e-13` INT4 dequantization parity and `10` Lean 4.36.0 proofs (`embedding-table-int4-hash-coalesce/`).
- **Wave 57:** `[Empirical Note — Not Promising / Falsified]` Uncoalesced thread-per-row FP16 (`>= 12.0x` slower), uniform INT4 without hot-row L2 pinning, and unresolved modulo hash bucketing (`> 0.5` Rel-L2 error) are falsified (`embedding-table-int4-hash-coalesce/`).
