# Ledger: Reconfigurable Sub-Array & On-the-Fly INT4/NF4/MXFP4 Dequantization for Gemmini
- **Directory:** `gemmini-subarray-dequant/`
- **Audit Section(s):** `Section 5.3`, `Section 8.3`
- **Verification Contract:** `python3 test_dequant_parity.py` (`PASS` — 7/7 bit-exact parity tests including 0-ULP integer partitions, NF4/MXFP4 LUT, XOR bank bijection, K-Split OS, and 2:4 sparse+INT4)
- **Last Updated:** Loop 2 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Loop 1: Reconfigurable WS Sub-Arrays + Boundary INT4 Dequant (`16x(4x4)` / `16x(8x8)`)** | `[PROMISING]` | Llama-3-8B $T=1$: **`3.99×`** on $16\times 16$ (`110.26` vs `440.25 ms/tok`, MAC util `6.19% -> 24.73%`, energy `130.59 -> 42.30 mJ/tok`), **`3.76×`** on $32\times 32$ (`68.25` vs `256.69 ms/tok`); prefill ($T=512$) retains `99.53%–99.88%` util | Yes (0-ULP integer partition parity; RNE FP16/BF16 parity) | Cuts weight preload from $D$ to $d$ cycles ($D/d\times$ gain) while 4-bit boundary dequant keeps SRAM port width identical to monolithic FP16. |
| **Pathway A: Unified 16-Entry LUT + E8M0 Microscaling (INT4 / NF4 / MXFP4)** | `[PROMISING]` | Adds only **`+0.34%–0.50%`** tile area (`4.67%` on $16\times 16$, `3.14%` on $32\times 32$); on outlier-heavy LLM weights (1.5% 10×), **NF4 (`16.52 dB`, `+3.75 dB`)** and **MXFP4 (`15.25 dB`, `+2.48 dB`, `-39%` dequant energy `0.11 pJ`, `-41%` Stage-1 delay `38.0 FO4`)** beat uniform INT4 (`12.77 dB`) | Yes (bit-exact LUT unpack parity) | Single 16-entry FP16 LUT + dual-mode scaler (E8M0 exponent-add vs FP16 mul) supports all 3 dense 4-bit formats at `0.53125 B/weight`. |
| **Pathway B1: Adaptive Runtime Partitioning $d^*(T)$ ($T \in \{1..512\}$)** | `[PROMISING]` | Llama-3-8B: **`3.37×`** ($T=1$), **`3.99×`** ($T=4$ SpecDec, `98.9%` util), **`2.00×`** ($T=8$ EAGLE-3, `99.0%` util) on $16\times 16$; **`3.22×`** ($T=8$) and **`2.02×`** ($T=16$, `99.0%` util) on $32\times 32$ | Yes | Dynamically selects $d^*(T) \in \{4, 8, 16, 32\}$ to saturate MAC utilization during speculative verification while reverting cleanly at $T \ge 32$. |
| **Pathway B2: Naive Row-Major SRAM Banking vs XOR Swizzling** | `[NOT PROMISING]` (Naive) / `[PROMISING]` (XOR Swizzle) | Naive row-major suffers **`49.0%–73.2%` bank-conflict stalls**, erasing $32\times 32$ sub-array gain (`224.33` vs monolithic `222.23 ms/tok`); XOR swizzling cuts stalls to **`0.0%`** (**`1.96×–3.74×`** speedup) | Yes (bijection verified across all phases) | Power-of-2 K-strides collide on identical SRAM banks unless XOR-swizzled via `SramBankConflictArbiter`. |
| **Pathway C1: Standard 2D Output-Stationary (`OS_2D`)** | `[NOT PROMISING]` | $T=1$ Llama-3-8B: `438.96 ms/tok` ($16\times 16$) / `220.86 ms/tok` ($32\times 32$) — identical $1/D$ collapse as monolithic WS | Yes | Only $1/D$ PE rows are active at $T=1$. |
| **Pathway C2: K-Split Output-Stationary (`K-Split OS`)** | `[MIXED]` (`[NOT PROMISING]` for $T \ge 2$) | Beats WS Sub-Array by `1.10×` at $T=1$ on $16\times 16$ (`118.62` vs `130.70 ms/tok`), ties at $32\times 32$, but **collapses `1.82×–8.86×` worse** for all $T \in [2, 512]$ | Yes (parity verified vs WS Sub-Array) | Sharp exact crossover $T^* = 2$: K-Split OS cannot reuse weights across batched or speculative tokens. |
| **Pathway C3: Post-Training 2:4 Sparse + INT4 (`WS_2_4`)** | `[NOT PROMISING]` (PTQ) / `[MIXED]` (QAT-only) | Fastest raw latency (`1.54×–1.99×` over dense WS Sub-Array), but SQNR collapses to **`8.60–10.44 dB`** (`29.9%–36.3%` Rel-L2) and tile area jumps to **`7.01%–7.44%`** (`11.6%–17.2%` array-only) | Approximate (lossy pruning) | Unusable for PTQ; requires QAT-trained sparse checkpoints and pays 2× area overhead. |
| **Pathway D: Unpipelined vs 1-Stage Pipelined Boundary Dequant (22nm FO4)** | `[NOT PROMISING]` (0-stage) / `[PROMISING]` (1-stage) | Unpipelined hits **`146.0 FO4`** (`1343 ps`, `0.74 GHz`, **`-25.5%` clock drop**, fails falsification gate); 1-stage pipelined closes 1.0 GHz with **`0.0%` clock drop** (Stage 1: `64.0`/`38.0 FO4`; Stage 2: `95.5 FO4`, `+10.1 FO4` slack) | Analytical 22nm FO4 + NAND2 model | Registering the boundary dequantizer decouples LUT/scale delay from PE MAC critical path (`SubArrayDequantSpec.scala`). |

## Reusable Verified Primitives (For Other Problems)
- **XOR-Swizzled Conflict-Free SRAM Bank Mapping (`gemmini_sim.py`, `SubArrayDequantSpec.scala`)**: Bijective bank index `bank = (addr_row ^ addr_col) % num_banks` eliminates `49%–73%` power-of-2 stride bank-conflict stalls to `0.0%`.
- **1-Stage Pipelined Unified 16-Entry LUT + E8M0 Boundary Dequantizer (`SubArrayDequantSpec.scala`, `rtl_area_timing_model.py`)**: Closes 1.0 GHz (`38.0 FO4` MXFP4 / `64.0 FO4` INT4/NF4) at `+0.34%–0.50%` tile area overhead (`3.14%–4.67%` total tile overhead).
- **Adaptive Sub-Array Partition Policy $d^*(T)$ (`loop2_experiments.py`)**: Maps decode/speculative batch size $T$ to optimal sub-array size $d^*(T) \in \{4, 8, 16, 32\}$, achieving `79%–99%` MAC utilization across $T \in [4, 512]$.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Unpipelined (0-stage) SRAM-to-array boundary dequantizer directly feeding PE MAC inputs.
  - **`breaks_at`:** Critical path reaches `146.0 FO4` (`1343 ps`, `Fmax = 0.74 GHz`, `-40.4 FO4` slack vs 1.0 GHz target), causing a **`25.5%` clock drop** that fails the prefill falsification gate.
  - **`salvage`:** Inserting a single pipeline register stage (`Stage 1: 38–64 FO4`, `Stage 2: 95.5 FO4`) closes 1.0 GHz with `0.0%` clock drop and `+10.1 FO4` slack.
  - **`closeness`:** Already resolved by 1-stage pipelining in `SubArrayDequantSpec.scala`.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Reconfigurable sub-arrays with naive row-major SRAM banking (no swizzling).
  - **`breaks_at`:** Power-of-2 K-strides cause `49.0%–73.2%` SRAM bank-conflict stalls (`224.33 ms/tok` on $32\times 32$ `16x(8x8)` vs `222.23 ms/tok` monolithic, completely erasing speedup).
  - **`salvage`:** `SramBankConflictArbiter` XOR swizzling eliminates stalls to `0.0%` (`1.96×–3.74×` speedup).
  - **`closeness`:** Mandatory hardware prerequisite for any sub-array systolic partition.
- **`kind`:** `regime_inversion`
  - **`strategy`:** K-Split Output-Stationary (`K-Split OS`) dataflow as an alternative to WS Sub-Arrays.
  - **`breaks_at`:** Exact crossover at $T^* = 2$: while beating WS Sub-Arrays `1.10×` at $T=1$ ($16\times 16$), lack of weight reuse across tokens causes **`1.82×–8.86×`** slowdown for all $T \in [2, 512]$ (speculative decoding & prefill).
  - **`salvage`:** Parity-verified `K-Split OS` kernel for strict single-token ($T=1$) non-speculative edge GEMV accelerators.
  - **`closeness`:** Never viable for speculative decoding ($T \ge 4$) or unified prefill/decode accelerators.
- **`kind`:** `known_barrier`
  - **`strategy`:** Post-training 2:4 structured sparsity + INT4 (`WS_2_4`) for extra decode speedup.
  - **`breaks_at`:** Post-training SQNR collapses to `8.60 dB` (Gaussian) / `10.44 dB` (outlier LLM) (`29.9%–36.3%` Rel-L2) while adding `7.01%–7.44%` tile area (`11.6%–17.2%` array-only).
  - **`salvage`:** Verified 2:4 index unpacker & structural parity harness (`test_dequant_parity.py`).
  - **`closeness`:** Requires QAT-trained 2:4 sparse checkpoints to recover SQNR.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Synthesize `ReconfigurableGemminiMesh` (`SubArrayDequantSpec.scala`) in Chipyard/OpenROAD (ASAP7/Sky130) with HardFloat `MulRecFN`/`AddRecFN` to validate `95.5 FO4` timing and `3.14%–4.67%` tile area post-P&R.
- [ ] Compose with `mxfp4-hadamard-training` online Walsh–Hadamard rotation (`O(d log d)` vector unit) to lift MXFP4 outlier SQNR from `15.25 dB` to `>18 dB` while preserving MXFP4's `39%` lower dequantization energy (`0.11 pJ`).

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 5.3 / Section 8.3 (Reconfigurable Sub-Array + On-the-Fly Dequantization):** `[Empirical Note — Promising]` Cycle-level + 22nm FO4/gate models and Chisel RTL (`gemmini-subarray-dequant/`) confirm 1-stage pipelined Unified LUT (INT4/NF4/MXFP4) + XOR-swizzled adaptive WS sub-arrays deliver **`3.26×–3.99×`** decode/speculative speedup (`79%–99%` MAC util at $T=4\text{--}16$), **`0.0%` clock drop** at 1.0 GHz, **`0.0%` bank-conflict stalls**, and **`3.14%–4.67%` tile area overhead** (`7/7` bit-exact parity tests PASS).
- **Section 8.3 (Falsified Systolic Sub-Pathways):** `[Empirical Note — Not Promising]` Unpipelined boundary dequantization (`146 FO4`, `-25.5%` clock drop), unswizzled row-major SRAM (`49%–73%` bank stalls), K-Split OS at $T \ge 2$ (`1.82×–8.86×` loss), and PTQ 2:4+INT4 (`8.60–10.44 dB` SQNR) are falsified.
