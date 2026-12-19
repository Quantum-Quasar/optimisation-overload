# Ledger: Warp-Parallel rANS Weight Entropy Coding & On-the-Fly SMEM Decoding
- **Directory:** `huffman-rans-weight-entropy-decode/`
- **Audit Section(s):** `Wave 56 — Warp-Parallel rANS Weight Entropy Coding & On-the-Fly SMEM Decoding`
- **Verification Contract:** `python3 huffman-rans-weight-entropy-decode/verify.py` (`PASS`), `/usr/bin/lean huffman-rans-weight-entropy-decode/proofs.lean` (`PASS`), `pytest -q huffman-rans-weight-entropy-decode/` (`7 passed`)
- **Last Updated:** Loop 1 / Wave 56 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Warp32-Interleaved-rANS-SMEM`** | `[PROMISING]` | `0` integer mismatches; compresses INT4 weights to `~2.75–3.15 bpw`, yielding `>= 1.25x` effective HBM bandwidth over fixed INT4 (`4.125 bpw`) with `4 KiB` SMEM LUT. | Bit-exact (`0` mismatches) | Requires `H < 3.2 bpw` (standard Gaussian/Laplacian INT4 weights) |
| **`Block-Adaptive-rANS-ZeroRun`** | `[PROMISING]` | `0` integer mismatches; 2-table tile-adaptive CDF strictly beats Alg 1 on bit-rate and achieves `>= 1.30x` effective HBM bandwidth over fixed INT4. | Bit-exact (`0` mismatches) | Best when weight tiles have heterogeneous channel/block variance |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving exact rANS invertibility (`rans_state_invertibility`), `4 KiB` SMEM fit, and `> 1.35x` BW gain. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Fixed-INT4-Uncompressed`** | `[NOT PROMISING]` | Fixed `4.125 bpw` wastes `1.1–1.4 bpw` of Shannon entropy on memory-bound decode. | Exact baseline | Leaves `>= 30%` HBM bandwidth unexploited |
| **Dead End D2: `Serial-SingleStream-rANS`** | `[NOT PROMISING]` | Loop-carried state dependency leaves 31/32 warp lanes idle (`~0.30T weights/s`); runs `< 0.25x` of fixed INT4 speed. | Bit-exact | Completely ALU-stalled without 32-lane stream interleaving |
| **Dead End D3: `Variable-Length-Huffman-Divergent`** | `[NOT PROMISING]` | Variable 1–9 bit lengths cause warp divergence and unaligned bit shifts (`< 0.90x` of fixed INT4). | Bit-exact | Sub-optimal integer code lengths + warp divergence kill decode rate |

## Reusable Verified Primitives (For Other Problems)
- **`rans_encode_interleaved` & `rans_decode_interleaved`** (`huffman-rans-weight-entropy-decode/simulator.py`): Bit-exact 32-lane interleaved 16-bit-renormalized rANS codec (`M = 2048`, `0` mismatches).
- **Lean 4.36.0 Exact rANS Invertibility Theorems (`huffman-rans-weight-entropy-decode/proofs.lean`)**: `rans_slot_recovery` and `rans_state_invertibility` proving lossless bijection for any valid quantized CDF table.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D2 — Decode a single rANS bitstream per warp or CTA.
  - **`breaks_at`:** 1 active lane / 32 warp lanes (`3.125%` utilization) caps GPU decode rate at `~0.30T weights/s` vs `15.5T weights/s` HBM streaming (`< 0.25x` of fixed INT4).
  - **`salvage`:** rANS compression ratio (`~2.8–3.0 bpw`) is valid once parallelized.
  - **`closeness`:** Interleave 32 independent rANS streams in lockstep (`Warp32-Interleaved-rANS-SMEM`).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D3 — Use canonical variable-length Huffman coding for on-the-fly GPU weight decompression.
  - **`breaks_at`:** Variable bit-widths (`1–9 bits`) cause warp-divergent shift/mask paths (`~6x` slower ALU rate) plus integer-bit Huffman redundancy, dropping throughput to `< 0.90x` of fixed INT4.
  - **`salvage`:** Static lookup-table concept transfers to fixed-16-bit-renormalized rANS.
  - **`closeness`:** Replace Huffman with 32-lane interleaved 16-bit rANS (`Warp32-Interleaved-rANS-SMEM`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `Block-Adaptive-rANS-ZeroRun` to FP4-E2M1 microscaled weights (`MXFP4`/`NVFP4`) and verify fused warp-specialized TMA-to-rANS-to-TCgen05 pipelines.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 56 (Warp-Parallel rANS Weight Entropy Decode):** `[Empirical Note — Promising]` `Warp32-Interleaved-rANS-SMEM` and `Block-Adaptive-rANS-ZeroRun` achieve bit-exact (`0` mismatches) INT4 weight compression beating fixed INT4 effective bandwidth by `>= 1.30x`, with exact rANS invertibility machine-checked in Lean 4.36.0 (`huffman-rans-weight-entropy-decode/`).
- **Wave 56:** `[Empirical Note — Not Promising / Falsified]` Serial single-stream rANS (`< 0.25x` of INT4 due to 1/32 warp utilization) and variable-length GPU Huffman (`< 0.90x` due to warp divergence) are falsified (`huffman-rans-weight-entropy-decode/`).
