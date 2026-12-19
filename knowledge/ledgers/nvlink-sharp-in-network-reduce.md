# Ledger: NVLink Switch SHARP In-Network FP16/BF16 AllReduce Bandwidth & Latency Speedup
- **Directory:** `nvlink-sharp-in-network-reduce/`
- **Audit Section(s):** `Wave 80 — NVLink Switch SHARP In-Network FP16/BF16 AllReduce Bandwidth & Latency Speedup`
- **Verification Contract:** `python3 nvlink-sharp-in-network-reduce/verify.py` (`PASS`), `/usr/bin/lean nvlink-sharp-in-network-reduce/proofs.lean` (`PASS`), `pytest -q nvlink-sharp-in-network-reduce/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 80 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`SHARP-Adaptive-Chunked-Pipeline`** | `[PROMISING]` | `28.13x` faster than Ring on NVL72 256 KB decode (`2.80 us` vs `78.67 us`), `1.64x–1.70x` faster on 64–128 MB gradients, `1.87x–1.90x` faster than unchunked SHARP, `0/256` FP16 overflows (`2.80e-3` rel err vs FP64). | Exact model + `< 5e-3` FP16 parity | Optimal chunk count `K* = sqrt(T_tx / delta_hdr)` required for large tensors |
| **`Hybrid-SHARP-Ring-Crossover-Router`** | `[PROMISING]` | Cuts contended NVL72/NVL36 large-tensor latency by an extra `10.5%–10.6%` (`195.95 us` vs `219.30 us`) by offloading residual traffic to P2P Ring while keeping `beta = 1.0` on small tensors. | Exact model | Gains materialize when `sharp_alu_eff < 1.0` and `T_sharp > 2(P-1)*alpha_p2p` |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving SHARP byte/hop dominance, pipeline speedup, and FP16 prescaling overflow safety. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Classic-Ring-AllReduce`** | `[NOT PROMISING]` | `28.13x` slower on NVL72 256 KB decode (`142` hops vs `2`) and `1.70x–1.90x` slower on 64–128 MB gradients. | Exact baseline | `2(P-1)` hop latency + `2(P-1)/P` bandwidth factor |
| **Dead End D2: `Unchunked-StoreAndForward-SHARP`** | `[NOT PROMISING]` | `1.87x–1.90x` slower than chunked SHARP on 64–128 MB tensors (`416.45 us` vs `219.30 us`). | Exact baseline | Serializes Tx and Rx, forfeiting full-duplex NVLink overlap |
| **Dead End D3: `Unscaled-Naive-FP16-SwitchReduce`** | `[NOT PROMISING]` | `256/256` (`100%`) FP16 overflow (`inf`) at `P = 72` under high-variance gradients. | Exact IEEE-754 binary16 model | `72 * 1400 > 65504` exceeds FP16 finite dynamic range |

## Reusable Verified Primitives (For Other Problems)
- **`sharp_chunked_pipeline_us` & `hybrid_sharp_ring_us` & `verify_fp16_prescaling_parity`** (`nvlink-sharp-in-network-reduce/simulator.py`): Optimal chunk-size solver, SHARP/Ring hybrid crossover router, and block-exponent FP16 prescaling verifier.
- **Lean 4.36.0 Collective Theorems (`nvlink-sharp-in-network-reduce/proofs.lean`)**: 10 zero-dependency theorems (`sharp_strictly_less_bytes_than_ring`, `nvl72_ring_71x_more_hops`, `pipelined_strictly_beats_store_and_forward`, `prescaled_fp16_nvl72_safe`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** Dead End D1 — Run Classic Ring AllReduce over NVLink Switch domains (`P = 8..72`).
  - **`breaks_at`:** At `P = 72`, Ring pays `142` serial hops (`78.67 us` vs `2.80 us` for 256 KB decode) and `1.972x` per-GPU link traffic (`372.22 us` vs `195.95 us` for 128 MB).
  - **`salvage`:** Residual P2P Ring links still provide `~10.5%` extra bandwidth when composed with contended SHARP via `Hybrid-SHARP-Ring-Crossover-Router`.
  - **`closeness`:** Use NVLS SHARP multicast/in-switch reduction for primary traffic.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D2 — Execute NVLS SHARP without chunk pipelining (full-tensor store-and-forward).
  - **`breaks_at`:** For `M >= 16 MB`, serializing Tx and Rx doubles transmission time (`416.45 us` vs `219.30 us` at 128 MB, `1.90x` slowdown).
  - **`salvage`:** Unchunked transfer is acceptable only for tiny `< 512 KB` latency-bound messages where `K* = 1`.
  - **`closeness`:** Pipeline into `K* = round(sqrt(T_tx / delta_hdr))` chunks.
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D3 — Accumulate `P = 72` FP16 tensors directly inside switch ALUs without exponent prescaling.
  - **`breaks_at`:** When per-GPU gradient entries average `1400` (`72 * 1400 = 100,800 > 65,504`), `256/256` entries overflow to `inf`.
  - **`salvage`:** Switch FP16 ALUs remain accurate (`2.80e-3` rel err vs FP64) when inputs are prescaled by `2^(-ceil(log2(P)))`.
  - **`closeness`:** Apply block-exponent prescaling before injection and rescale after multicast.
