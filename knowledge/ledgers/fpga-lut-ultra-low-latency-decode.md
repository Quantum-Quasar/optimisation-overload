# Ledger: FPGA LUT-Based Persistent Single-Batch LLM Decode Pipeline
- **Directory:** `fpga-lut-ultra-low-latency-decode/`
- **Audit Section(s):** Wave 31 — FPGA LUT-Based Persistent Single-Batch LLM Decode with Bit-Serial Streaming
- **Verification Contract:** `python3 fpga-lut-ultra-low-latency-decode/verify.py` (`PASS`)
- **Last Updated:** Wave 31 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`LUT-BitSerial-DA-GEMV`** ($g=4$ Distributed-Arithmetic Bit-Serial GEMV) | `[PROMISING]` | `0` integer mismatches (`b=2,3,4`), `0.0` FP64 err, `0` DSP48 slices used (vs `256`), strict linear cycle scaling with bitwidth $b$ | Bit-exact integer parity (Lean 4 proved) | Optimal for $b \le 4$ and $B = 1\text{--}4$; at high batch $B \ge 32$, DSP/systolic MAC reuse dominates |
| **`PingPong-ZeroStall-PersistentDecode`** (256-Bit Aligned Double-Buffered HBM + Persistent URAM) | `[PROMISING]` | `0` HBM stall cycles, `0 B` off-chip activation traffic, `99.71%` PE utilization, `123.237 µs/layer` (`1.519×` vs DSP-Unbuf, `1.497×` vs Unaligned) | Exact cycle-accurate schedule (Lean 4 proved) | Requires aligned tile size $(T_m, T_k)$ satisfying $C_{\text{fetch}}(T_m, T_k, b) \le C_{\text{comp}}(T_m, T_k, b)$ |
| **`DSP-BitParallel-Unbuffered-Decode`** (Sequential HBM Fetch + DSP48 Array) | `[NOT PROMISING]` | `187.200 µs/layer` (`1.519×` slower), `9,344` HBM stall cycles, burns `256` DSP48 slices | Exact cycle model | Pays full HBM burst + AXI latency every tile and cannot scale speed down for 2–3 bit weights |
| **`Unaligned-SmallTile-HBM-Stream`** (`Tk=64` Small Unaligned Tiles) | `[NOT PROMISING]` | `184.440 µs/layer` (`1.497×` slower), `24,552` HBM stall cycles, `66.62%` PE utilization | Exact cycle model | Breaks HBM row-buffer locality (`25%` BW eff), violating $C_{\text{fetch}} \le C_{\text{comp}}$ |

## Reusable Verified Primitives (For Other Problems)
- **`DA-LUT-BitSerial-GEMV` (`fpga-lut-ultra-low-latency-decode/simulator.py`: `lut_bitserial_da_gemv_exact` & `proofs.lean`: `bit_serial_2bit_exact`, `da_lut_group2_exact`)**: Bit-exact $g=4$ Distributed-Arithmetic LUT bit-serial matrix-vector engine with `0` DSP48 usage and linear $O(b)$ bitwidth scaling.
- **`PingPong-ZeroStall-Contract` (`fpga-lut-ultra-low-latency-decode/proofs.lean`: `pingpong_zero_stall_guarantee`, `pingpong_strictly_beats_unbuffered`)**: Exact double-buffered pipeline formula `c_fetch + (N-1)*max(c_comp, c_fetch) + c_comp < N*(c_fetch + c_comp)` and zero-stall sufficiency condition $C_{\text{fetch}} \le C_{\text{comp}}$.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Sequential (unbuffered) HBM weight fetch paired with bit-parallel DSP48 MAC arrays for single-batch ($B=1$) 3-bit LLM decode.
  - **`breaks_at`:** Every tile stalls for `c_fetch = 146` cycles (`9,344` total stall cycles across 64 tiles), slowing latency by `1.519×` (`187.2` vs `123.237 µs`) while consuming `256` DSP48 slices that operate at fixed 1 MAC/cycle regardless of 3-bit quantization.
  - **`salvage`:** DSP48 bit-parallel arrays remain optimal for high-precision (`FP16`/`INT8`) high-batch ($B \ge 32$) GEMM prefill where weights are reused across many tokens.
  - **`closeness`:** Adding ping-pong double buffering + switching to $g=4$ LUT-DA bit-serial PEs eliminates all `9,344` stall cycles and frees 100% of DSP48 slices.

- **`kind`:** `hardware_wall`
  - **`strategy`:** Streaming small unaligned tiles (`Tk = 64`) over HBM2e without 256-bit AXI burst coalescing or persistent on-chip activation storage.
  - **`breaks_at`:** Small tiles cause HBM row-buffer misses collapsing effective bandwidth from `90%` (`414 GB/s`) to `25%` (`115 GB/s`), inverting the zero-stall condition ($C_{\text{fetch}} > C_{\text{comp}}$) and injecting `24,552` HBM stall cycles (`PE utilization = 66.62%`, `1.497×` slower).
  - **`salvage`:** Small tiles reduce on-chip double-buffer BRAM footprint by `16×` when HBM bandwidth is not the bottleneck.
  - **`closeness`:** Enlarging tile width to `Tk = 1024` aligned to 256-bit AXI bursts restores `90%` HBM efficiency and guarantees `0` stall cycles.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `LUT-BitSerial-DA-GEMV` to mixed-precision outlier channels (3-bit LUT-DA bulk + 8-bit sparse outlier path in unused DSP48s) to preserve perplexity on $\pm 12\sigma$ activation outliers.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 31 (FPGA LUT Persistent Decode):** `[Empirical Note — Promising]` `LUT-BitSerial-DA-GEMV` + `PingPong-ZeroStall-PersistentDecode` achieves bit-exact integer parity (`0` mismatches for `b=2,3,4`), `0` HBM stall cycles, `0` DSP48 slices, `0 B` off-chip activation traffic, and `99.71%` PE utilization (`123.237 µs/layer`, `1.519×` faster than unbuffered DSP48 and `1.497×` faster than unaligned small-tile HBM; 10 Lean 4 theorems proved).
- **Wave 31 (FPGA LUT Persistent Decode):** `[Empirical Note — Not Promising / Falsified]` Unbuffered DSP48 bit-parallel decode stalls `9,344` cycles and wastes `256` DSP48s (`1.519×` slower); unaligned `Tk=64` HBM streaming collapses HBM efficiency to `25%`, injecting `24,552` stall cycles (`1.497×` slower).
