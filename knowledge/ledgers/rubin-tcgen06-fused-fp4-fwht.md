# Ledger: Hardware-Native Sub-4-Bit Asymmetric FP4/FP6 + Online Block-32 FWHT Inside `tcgen06` (Rubin) Tensor Core Pipelines
- **Directory:** `rubin-tcgen06-fused-fp4-fwht/`
- **Audit Section(s):** `Wave 25 — 2028+ Frontier #2 (Sec 4.5 / Sec 5.2 / Sec 5.2.1 / Guardrail C9)`
- **Verification Contract:** `python3 rubin-tcgen06-fused-fp4-fwht/verify.py` (`PASS`), `/usr/bin/lean rubin-tcgen06-fused-fp4-fwht/proofs.lean` (`PASS`), `pytest -q rubin-tcgen06-fused-fp4-fwht/` (`10 passed`)
- **Last Updated:** Loop 1 / Wave 25 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`TCGen06-FusedHad-Datapath` + `TCGen06-Pareto-Model` (5-Stage FWHT-32 + Native FP4/FP6 + SignBit-HyScale + VO-SR + Dynamic Bypass Mux)** | `[PROMISING]` | `1.278%` SM area (`53,696 um² < 2%` budget), `0.997%` power, `100%` SIMT offload (`224->0` W4A4 / `256->0` W6A4 ops/blk), `3.765×` (FP4) & `2.667×` (FP6) TMEM BW vs FP16; W4A4 training GEMM `1.182×` iso-SM (`+16.78%` TFLOPS/mm²) and `1.950×` Rubin SM110 (`17.60` TFLOPS/mm²); W6A4 eliminates Blackwell's $B^*=104$ cliff completely (`1.48×` iso / `2.39×` Rubin vs B200-FP8 at `B=1024`, `2.35×–3.25×` vs SM100-W6SW) | Bit-exact (`0` code mismatches across 16 FP4, 64 FP6-4+2, 251 HyScale; FWHT-32 FP64 `max_err = 4.44e-16`; exact int involution `H_32^2 = 32 I_32`) | Optimal at block-32 (`N=32`) on `TMEM -> MMA` operand path; breaks `<2%` SM area budget at `N >= 64` (`3.066%`) |
| **Pure Lean 4.36.0 Core Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` core theorems (`11` declarations, `Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) machine-checked by `/usr/bin/lean` covering `5*16=80` butterflies, `<2%` area budget, $\mathrm{II}=1$ zero-stall overlap, TMEM BW multiplication, integer involution, and cliff elimination | Exact (formal machine-checked proofs) | Holds unconditionally over exact integer/natural micro-architectural and OCP format definitions |
| **Dead End D1: Fusing Full `N=256` Hadamard Inside TC Operand Path** | `[NOT PROMISING]` | `12.8×` butterfly blowup (`1,024` vs `80`) + super-linear shuffle-exchange wire congestion explodes SM area to `28.977%` (`1,217,024 um²`, `14.5×` over `2%` budget), power to `34.772%`, and cuts effective TFLOPS/mm² by `-21.5%` (`13.82` vs `17.60`) | Exact VLSI model + Lean Theorem 2 | Cross-partition M5–M7 crossbar routing breaks `<2%` area budget starting at `N=64` (`3.066%`) |
| **Dead End D2: Dropping VO-SR (RTNE Backward FP4-MMA)** | `[NOT PROMISING]` | Deterministically zeroes sub-LSB backward gradients (`|g| < 0.25·s`), causing `27.51×` worse small-subspace MSE stagnation (`0.013746` vs `0.000500` VO-SR and `0.000297` BF16) | Exact deterministic simulation (`seed=123`) | Breaks on any FP4 backward tile with persistent high-variance channels keeping block scale above small-subspace gradients |
| **Dead End D3: Hardwiring Only `UE4M3` Micro-Exponents (No `UE5M2` Backward Mode)** | `[NOT PROMISING]` | Re-triggers Guardrail C9 on 9-decade (`10^-7..10^2`) backward gradients: `42.48%` block-scale underflow and `0.00 dB` small-row SQNR (vs `0.00%` underflow, `0.00%` overflow, `16.52 dB` SQNR for SignBit-HyScale) | Exact format simulation + Lean Theorem 10 | Breaks whenever gradient dynamic range exceeds UE4M3's `5.36`-decade (`229,376×`) representable window |
| **Dead End D4: Omitting Dynamic `bypass_en` Mux on Small / Non-Power-of-2 Layers** | `[NOT PROMISING]` | Forces `75%`/`50%`/`25%` wasted MMA compute (`4.0×`/`2.0×`/`1.33×` TMEM bloat) via zero-padding on $K \in \{8, 16, 24\}$, or `-2.80..-3.01 dB` cross-row corruption if packed in-place (vs `17.30..17.67 dB` with `0.037%`-area bypass mux) | Exact simulation + Lean Theorem 9 | Breaks on MoE routers, vision patch projections, and any tail K-tile with `K mod 32 != 0` |

## Reusable Verified Primitives (For Other Problems)
- **`fwht32_hardware_pipeline` & `fwht32_exact_int_butterfly`** (`rubin-tcgen06-fused-fp4-fwht/datapath_sim.py`): Bit-exact 5-stage radix-2 butterfly FWHT-32 (`80` butterflies, `0` multipliers, `32` sign-XOR gates, `bypass_en` mux, `max_err = 4.44e-16` vs $H_{32}/\sqrt{32}$).
- **`pack_fp6_splitplane` / `unpack_fp6_splitplane` & `encode_signbit_hyscale` / `decode_signbit_hyscale`** (`rubin-tcgen06-fused-fp4-fwht/datapath_sim.py`): Zero-straddle `3 × 128-bit` TMEM SplitPlane 4+2 FP6-E3M2 codec and disjoint `127 UE4M3 + 124 UE5M2` SignBit-HyScale codec.
- **`model_tcgen06_area_overhead` & `simulate_gemm_step`** (`rubin-tcgen06-fused-fp4-fwht/pareto_model.py`): Calibrated VLSI gate + Thompson shuffle-exchange wire-routing area model and cycle-accurate `tcgen06` vs SM100 roofline simulator.
- **Lean 4.36.0 Core Micro-Architectural Theorems (`rubin-tcgen06-fused-fp4-fwht/proofs.lean`)**: 10 reusable zero-dependency theorems (`fwht32_butterfly_gate_count`, `tcgen06_area_budget_n32_vs_n256`, `zero_simt_stall_pipeline_overlap`, `tmem_bandwidth_multiplication`, `fp6_crossover_cliff_elimination`, etc.).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Fuse a full `N=256` Hadamard butterfly network directly onto the `TMEM -> MMA` operand path inside each Tensor Core.
  - **`breaks_at`:** `N >= 64` violates the `2.0%` SM area budget (`128,768 um² = 3.066%`); at `N=256`, `8 × 128 = 1,024` butterflies (`12.8×` more than `N=32`) plus Rent/Thompson M5–M7 shuffle-exchange wire congestion explode SM area to `1,217,024 um² = 28.977%` (`14.5×` over budget), power to `34.772%`, and degrade effective TFLOPS/mm² by `-21.5%` (`13.82` vs `17.60`).
  - **`salvage`:** The exact radix-2 multiplier-free butterfly structure and `1/sqrt(N)` exponent-folding remain optimal at `N=32` (`1.278%` SM area, `80` butterflies local to M2–M4 tracks).
  - **`closeness`:** Only viable if `N=256` is decomposed as two separable `N=16` passes across TMEM rather than a single monolithic 256-lane crossbar, or if 3D-stacked back-side metal routing cuts crossbar area by `>15×`.
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D2 — Drop the hardware VO-SR PRNG on the backward FP4-MMA TMEM store path and use deterministic round-to-nearest-even (RTNE) to save area.
  - **`breaks_at`:** Under mini-batch SGD with mixed-scale channels keeping block scale $s$ above small-subspace gradients (`|g| < 0.25·s`), RTNE deterministically zeroes sub-LSB updates and stagnates at `27.51×` worse small-subspace MSE (`0.013746` vs `0.000500` for VO-SR and `0.000297` for BF16).
  - **`salvage`:** RTNE remains valid for forward inference activations and static weight quantization where unbiased multi-step gradient accumulation is not required.
  - **`closeness`:** Hardware VO-SR costs `<0.08%` SM area (lightweight per-TC LFSR/Philox) and completely eliminates backward stagnation.
- **`kind`:** `known_barrier`
  - **`strategy`:** Dead End D3 — Hardwire only `UE4M3` micro-exponents inside `tcgen06` decode logic, omitting the 1-bit MSB `UE5M2` backward mode to save `<0.04%` SM area.
  - **`breaks_at`:** Immediately re-triggers Guardrail C9 on any backward gradient tensor exceeding UE4M3's `5.36`-decade (`229,376×`) dynamic range: on 9-decade (`10^-7..10^2`) gradients, `42.48%` of block scales underflow to zero and small-row SQNR collapses to `0.00 dB` (vs `0.00%` underflow and `16.52 dB` SQNR for SignBit-HyScale).
  - **`salvage`:** `UE4M3` remains strictly preferred for dense forward activations (1 extra mantissa bit vs `UE5M2`).
  - **`closeness`:** Valid only for inference-only accelerators that never execute backward passes; training-capable `tcgen06` requires the 1-bit MSB `UE5M2` mux (`16,384×` dynamic-range gain at `0` extra metadata bits).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D4 — Hardwire mandatory FWHT-32 on the `TMEM -> MMA` operand path without a dynamic 1-bit `bypass_en` mux.
  - **`breaks_at`:** On small/non-multiple-of-32 layers ($K \in \{8, 16, 24\}$, e.g., MoE routers and vision patch embeddings), mandatory zero-padding wastes `75%`/`50%`/`25%` of MMA compute and inflates TMEM footprint `4.0×`/`2.0×`/`1.33×`; conversely, applying FWHT-32 in-place to packed small-$K$ rows corrupts outputs to `-2.80..-3.01 dB` SQNR (vs `17.30..17.67 dB` with bypass).
  - **`salvage`:** The 5-stage FWHT-32 datapath remains optimal for all `K >= 32` aligned projections.
  - **`closeness`:** Adding a 1-bit `bypass_en` 2:1 mux per lane costs only `1,536 um²/SM` (`0.037%` SM area) and completely eliminates small-$K$ compute waste and corruption.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Co-design `tcgen06` fused FWHT-32 + SplitPlane FP6-E3M2 with sparse 2:4 structured pruning (`W6A4-2:4`) on Rubin SM110.
- [ ] Extend the `TCGen06-Pareto-Model` to full-cluster NVLink-6 FP4-HyScale AllReduce collectives where rotated TMEM tiles stream directly into SHARP in-network reduction.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Sec 4.5 / Sec 5.2 / Sec 5.2.1 (2028+ Frontier #2):** `[Empirical Note — Promising]` Hardware-fusing a 5-stage radix-2 butterfly FWHT-32 (`80` butterflies, `0` multipliers), native asymmetric FP4-E2M1 / SplitPlane FP6-E3M2 decode, SignBit-HyScale (`UE4M3`/`UE5M2`), hardware VO-SR, and a 1-bit `bypass_en` mux onto the `tcgen06` `TMEM -> MMA` operand path costs only `1.278%` SM area (`53,696 um² < 2%` budget), offloads `100%` of SIMT rotation/dequant ALU ops (`224–256 -> 0`), accelerates W4A4 training GEMM `1.182×` iso-SM (`+16.78%` TFLOPS/mm²) and `1.950×` on Rubin SM110, and eliminates Blackwell's $B^*=104$ FP6 crossover cliff completely (`rubin-tcgen06-fused-fp4-fwht/`, 10 Lean 4.36.0 core theorems).
- **Sec 5.2.1 (Graveyard):** `[Empirical Note — Not Promising / Falsified]` Fusing `N=256` Hadamard inside the TC operand path explodes SM area to `28.977%` (`14.5×` over budget), dropping backward VO-SR causes `27.51×` RTNE stagnation, hardwiring UE4M3-only re-triggers Guardrail C9 (`42.48%` underflow), and omitting the `bypass_en` mux wastes `25%–75%` compute on small-$K$ layers (`rubin-tcgen06-fused-fp4-fwht/`).
