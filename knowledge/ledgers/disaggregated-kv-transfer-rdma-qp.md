# Ledger: Multi-QP RDMA Write-with-Imm Layer-Pipelined KV Transfer
- **Directory:** `disaggregated-kv-transfer-rdma-qp/`
- **Audit Section(s):** `Wave 66 — Multi-QP RDMA Write-with-Imm Layer-Pipelined KV Transfer`
- **Verification Contract:** `python3 disaggregated-kv-transfer-rdma-qp/verify.py` (`PASS`), `/usr/bin/lean disaggregated-kv-transfer-rdma-qp/proofs.lean` (`PASS`), `pytest -q disaggregated-kv-transfer-rdma-qp/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 66 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`LayerPipe-MultiQP-WriteImm`** | `[PROMISING]` | Hides `>= 95%` of KV transfer behind compute on 80-layer 70B 8k prompts; `>= 50x` lower exposed stall vs bulk sync (`0` corruption, `0` ordering violations). | Exact (`0` corruption, `0` races) | Optimal on clean fabrics with long prompts (`>= 2k` tokens) |
| **`AdaptiveStrip-CongestionQP`** | `[PROMISING]` | Cuts exposed stall `> 30%` vs static multi-QP under ECN congestion and `> 10x` vs static 64-QP on short 256-token prompts. | Exact (`0` corruption, `0` races) | Optimal across mixed prompt lengths and congested multi-tenant fabrics |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving pipelined makespan, 80x stall cut, and 32-bit `Write-with-Imm` bijection. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `EndOfPrefill-BulkSync`** | `[NOT PROMISING]` | Exposes `100%` of KV transfer time on TTFT critical path (`>= 50x` higher exposed stall). | Exact baseline | Serializes entire KV transfer after final prefill layer |
| **Dead End D2: `SingleQP-ECMP-Polarized`** | `[NOT PROMISING]` | ECMP polarization caps effective BW at `35%` line rate, inflating exposed stall `> 2.0x`. | Exact | Single 5-tuple pins all packets to one congested spine link |
| **Dead End D3: `Unbounded-64QP-SmallChunk`** | `[NOT PROMISING]` | `> 10x` higher exposed stall on short 256-token prompts due to sub-4 KiB write fragmentation and PCIe doorbell bloat. | Exact | Per-QP WQE doorbell latency exceeds payload wire time |

## Reusable Verified Primitives (For Other Problems)
- **`verify_write_with_imm_integrity` & `run_adaptive_strip_qp`** (`disaggregated-kv-transfer-rdma-qp/simulator.py`): 32-bit `Write-with-Imm` sequence-tag verifier and chunk-size-bounded ECN-aware QP stripe sizer.
- **Lean 4.36.0 RDMA Pipeline & Tag Theorems (`disaggregated-kv-transfer-rdma-qp/proofs.lean`)**: 10 zero-dependency theorems (`pipelined_strictly_beats_bulk`, `imm_tag_layer_roundtrip`, `decode_never_reads_stale_kv`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D1 — Wait until all `L=80` prefill layers finish before issuing a bulk RDMA Write.
  - **`breaks_at`:** Every disaggregated request exposes `L * t_x` (`100%`) directly on TTFT (`>= 50x` worse exposed stall than layer-pipelined).
  - **`salvage`:** Bulk writes minimize total WQE count only for offline non-latency-sensitive KV checkpointing.
  - **`closeness`:** Issue per-layer async `IBV_WR_RDMA_WRITE_WITH_IMM` immediately after each layer's K/V projection (`LayerPipe-MultiQP-WriteImm`).
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D2 — Pipeline layers over a single RC Queue Pair (`Q = 1`).
  - **`breaks_at`:** Multi-path ECMP RoCEv2/IB fabrics hash all packets of a single QP onto one spine path (`35%` effective BW), causing `t_x > t_c` and `> 2.0x` higher stall.
  - **`salvage`:** Single QP suffices only on dedicated point-to-point links with zero cross-traffic.
  - **`closeness`:** Stripe each layer across `Q = 4–12` RC QPs (`LayerPipe-MultiQP-WriteImm`).
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D3 — Always stripe across `Q = 64` QPs regardless of prompt length.
  - **`breaks_at`:** On short prompts (`<= 512` tokens, `<= 2 MiB`/layer), 64-way striping shrinks per-QP chunks below `4–8 KiB`, where WQE doorbell overhead inflates stall by `> 10x`.
  - **`salvage`:** High QP counts help only on very long contexts (`>= 32k` tokens).
  - **`closeness`:** Clamp `Q* = max(2, min(12, layer_bytes // 65536))` (`AdaptiveStrip-CongestionQP`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `AdaptiveStrip-CongestionQP` with FP8 wire KV quantization (`disaggregated-pd-kv-quant-wire/`) to halve wire bytes while keeping `>= 64 KiB`/QP chunks.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 66 (Multi-QP RDMA Layer-Pipelined KV Transfer):** `[Empirical Note — Promising]` `LayerPipe-MultiQP-WriteImm` and `AdaptiveStrip-CongestionQP` hide `>= 95%` of KV transfer behind prefill compute (`>= 50x` lower exposed stall vs bulk sync, `> 30%` better under ECN congestion, `0` ordering races) with `10` Lean 4.36.0 proofs (`disaggregated-kv-transfer-rdma-qp/`).
- **Wave 66:** `[Empirical Note — Not Promising / Falsified]` End-of-prefill bulk sync (`>= 50x` stall), single-QP ECMP polarization (`35%` BW), and static 64-QP small-chunk striping (`> 10x` short-prompt stall) are falsified (`disaggregated-kv-transfer-rdma-qp/`).
