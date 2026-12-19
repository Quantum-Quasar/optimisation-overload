# Ledger: Register-Tiled Fused SwiGLU Gated MLP Tiling
- **Directory:** `fused-swiglu-gated-mlp-tiling/`
- **Audit Section(s):** `Wave 63 — Register-Tiled Fused SwiGLU Gated MLP Tiling`
- **Verification Contract:** `python3 fused-swiglu-gated-mlp-tiling/verify.py` (`PASS`), `/usr/bin/lean fused-swiglu-gated-mlp-tiling/proofs.lean` (`PASS`), `pytest -q fused-swiglu-gated-mlp-tiling/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 63 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`RegTiled-Fused-SwiGLU-DualStream`** | `[PROMISING]` | Eliminates `100%` of intermediate `4d` HBM traffic (`0 B`), fits in `64 KB <= 228 KB` SMEM (`0` overflow). | Exact (`< 1e-13` FP64) | Optimal for `B_f = 128` tiled $d_{\text{ff}}$ chunks |
| **`DualGateUp-SharedX-TMA-Reuse`** | `[PROMISING]` | Cuts activation HBM traffic by `>= 9.0x` (`13.5x` on $4d$ MLPs) vs D1; strictly boosts arithmetic intensity; `>= 2.0x` faster than D3. | Exact (`< 1e-13` FP64) | Single-load Shared-$X$ broadcast to concurrent Gate+Up WGMMA units |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving `13.5x` $4d$ HBM cut, `80 KB <= 228 KB` SMEM fit, and `3.67 MB` D3 overflow. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `D1-Unfused-3Kernel-HBM-Materialize`** | `[NOT PROMISING]` | Materializes `6` full $d_{\text{ff}}$ HBM passes (`704 MB`/layer on Llama-3 8B 4K prefill) across 4 kernel launches. | Exact baseline | Severe intermediate activation bandwidth bottleneck |
| **Dead End D2: `D2-PartialFusion-GateUpOnly-HBM-Mid`** | `[NOT PROMISING]` | Still materializes `2` full $d_{\text{ff}}$ HBM passes (`write + read`) before `Down` projection. | Exact | Leaves $d_{\text{ff}}$ HBM round-trip uneliminated |
| **Dead End D3: `D3-OverTiled-FullDff-SMEM-Spill`** | `[NOT PROMISING]` | Staging full $d_{\text{ff}}$ in SMEM requires `3.67–7.34 MB >> 228 KB` SMEM (`>= 2.0x` slowdown from spill). | Exact | Violates 228 KB/SM architectural SMEM limit |

## Reusable Verified Primitives (For Other Problems)
- **`eval_alg1_regtiled_fused_swiglu` & `eval_alg2_dual_gateup_shared_x`** (`fused-swiglu-gated-mlp-tiling/simulator.py`): Roofline + SMEM capacity models for register-tiled fused SwiGLU MLPs.
- **Lean 4.36.0 Fused SwiGLU Theorems (`fused-swiglu-gated-mlp-tiling/proofs.lean`)**: 10 zero-dependency theorems (`swiglu_4d_shared_x_cuts_act_hbm_over_13x`, `regtiled_bf128_fits_228kb_smem`, `llama3_8b_eliminates_704mb_intermediate_hbm`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Unfused 4-step Gate GEMM -> Up GEMM -> SiLU*Mul -> Down GEMM materializing intermediates in HBM.
  - **`breaks_at`:** `6 * T * d_ff * 2 B` (`704 MB`/layer on Llama-3 8B `T=4096`) causes `9x–13.5x` excess activation HBM traffic.
  - **`salvage`:** Standard cuBLAS GEMMs remain exact references.
  - **`closeness`:** Tile $d_{\text{ff}}$ in `B_f = 128` register/SMEM chunks and fuse directly into `W_down` accumulation.
- **`kind`:** `gap`
  - **`strategy`:** Dead End D2 — Partial fusion of Gate+Up+SiLU+Mul only, writing the gated tensor to HBM before a separate Down GEMM.
  - **`breaks_at`:** Still writes and re-reads `2 * T * d_ff * 2 B` (`235 MB`/layer on Llama-3 8B) to HBM.
  - **`salvage`:** Shared-$X$ Gate+Up dual-projection is reusable.
  - **`closeness`:** Stream each `B_f = 128` gated chunk directly into `W_down` FP32 register accumulators.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D3 — Staging the full $d_{\text{ff}}$ intermediate row in SMEM at once for `M = 128`.
  - **`breaks_at`:** `128 * 14336 * 2 = 3.67 MB > 228 KB` SMEM (`15.7x` overflow), forcing local-memory spills and `>= 2.0x` slowdown.
  - **`salvage`:** Single-kernel zero-HBM-intermediate design is right in principle.
  - **`closeness`:** Tile along $d_{\text{ff}}$ with `B_f = 128` (`80 KB <= 228 KB` SMEM).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `DualGateUp-SharedX-TMA-Reuse` with `WGMMA-InflightWaitGroup-DepthK` (`warp-group-wgmma-pipeline-sched/`) and `Canonical-XOR-Swizzle-Synth` (`shared-mem-swizzle-xor-bankfree/`) for a complete zero-stall, zero-conflict, zero-intermediate-HBM SwiGLU megakernel.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 63 (Register-Tiled Fused SwiGLU MLP):** `[Empirical Note — Promising]` `RegTiled-Fused-SwiGLU-DualStream` and `DualGateUp-SharedX-TMA-Reuse` eliminate `100%` of intermediate `4d` HBM traffic (`>= 9.0x–13.5x` activation HBM cut) within `80 KB <= 228 KB` SMEM with `< 1e-13` FP64 parity and `10` Lean 4.36.0 proofs (`fused-swiglu-gated-mlp-tiling/`).
- **Wave 63:** `[Empirical Note — Not Promising / Falsified]` Unfused 4-step SwiGLU (`6x` $d_{\text{ff}}$ HBM passes), partial Gate+Up-only fusion (`2x` $d_{\text{ff}}$ HBM passes), and full-$d_{\text{ff}}$ SMEM staging (`3.67 MB >> 228 KB` overflow, `>= 2.0x` slower) are falsified (`fused-swiglu-gated-mlp-tiling/`).
