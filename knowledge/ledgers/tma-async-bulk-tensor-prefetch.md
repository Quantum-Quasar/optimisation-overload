# Ledger: Hopper/Blackwell TMA Multi-Stage Circular-Pipeline Depth Optimization
- **Directory:** `tma-async-bulk-tensor-prefetch/`
- **Audit Section(s):** `Wave 63 — Hopper/Blackwell TMA Circular-Pipeline Depth Optimization`
- **Verification Contract:** `python3 tma-async-bulk-tensor-prefetch/verify.py` (`PASS`), `/usr/bin/lean tma-async-bulk-tensor-prefetch/proofs.lean` (`PASS`), `pytest -q tma-async-bulk-tensor-prefetch/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 63 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`TMA-LittleLaw-Optimal-StageDepth`** | `[PROMISING]` | `>= 85%` Tensor Core utilization; `>= 3.5x` faster than D1, `>= 1.8x` faster than D2, `>= 2.0x` faster than D3; `0` SMEM overflows. | Exact (`< 1e-13` FP64) | Optimal when $S^* \cdot B_{\text{stage}} \le 212\text{ KB}$ usable SMEM |
| **`TMA-Asymmetric-AB-SplitRing`** | `[PROMISING]` | Matches peak latency hiding with `<=` symmetric SMEM usage and `0` overflows across asymmetric tile shapes. | Exact (`< 1e-13` FP64) | Best when $B_A \neq B_B$ (skinny-M decode or rectangular prefill tiles) |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving Little's Law zero-stall, SMEM bounds, and D2/D3 failures. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `D1-Sync-SingleStage-NoPrefetch`** | `[NOT PROMISING]` | Exposes full 400–420c HBM latency per K-tile (`>= 3.5x` slower). | Exact baseline | Zero compute-memory overlap |
| **Dead End D2: `D2-Static-DoubleBuffer-Fixed2`** | `[NOT PROMISING]` | Fixed $S=2$ covers only `160–220` cycles of `400–420`c HBM latency (`>= 1.8x` slower). | Exact | Ampere double-buffering breaks when FP8/FP4 MMA latency drops below 120 cycles |
| **Dead End D3: `D3-Overprovisioned-DeepRing-SMEMSpill`** | `[NOT PROMISING]` | Fixed $S=10$ exceeds `228 KB/SM` SMEM on all workloads (`>= 2.0x` slower from spill). | Exact | Hard 228 KB SMEM architectural wall |

## Reusable Verified Primitives (For Other Problems)
- **`eval_alg1_little_law_optimal_depth` & `eval_alg2_asymmetric_ab_split_ring`** (`tma-async-bulk-tensor-prefetch/simulator.py`): Analytic Little's Law + SMEM-constrained circular TMA stage selectors.
- **Lean 4.36.0 TMA Pipeline Theorems (`tma-async-bulk-tensor-prefetch/proofs.lean`)**: 10 zero-dependency theorems (`little_law_zero_stall`, `asymmetric_ring_saves_smem`, `h100_fp8_6stage_feasible_and_hides_latency`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Synchronous single-stage (`S=1`) global-to-shared loads with `__syncthreads()`.
  - **`breaks_at`:** `L_hbm = 400–420` cycles vs `T_mma = 80–110` cycles leaves Tensor Cores idle `> 75%` of the time (`>= 3.5x` slowdown).
  - **`salvage`:** Single-stage indexing uses minimal SMEM (`16–40 KB`).
  - **`closeness`:** Use `cp.async.bulk.tensor` with `mbarrier.expect_tx` circular ring depth $S^* \ge 5$.
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D2 — Classic Ampere-era fixed double buffering (`S=2`).
  - **`breaks_at`:** Whenever `2 * T_mma < L_hbm` (e.g., `2 * 96 = 192 < 412` on H100 FP8), `S=2` exposes `> 200` stall cycles per K-tile (`>= 1.8x` slowdown).
  - **`salvage`:** Double buffering suffices only for slow FP32/TF32 tiles with `T_mma >= 220` cycles.
  - **`closeness`:** Scale circular depth dynamically to `ceil((L_hbm + L_tma) / T_mma) + 1`.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D3 — Overprovisioned fixed `S=10` deep circular ring.
  - **`breaks_at`:** Exceeds `228 KB/SM` SMEM (`400 KB > 228 KB` on BF16 `64x256x64`), forcing local-memory spill and `>= 2.0x` slowdown.
  - **`salvage`:** Deep pipelines hide HBM jitter when tile bytes are small (`<= 16 KB`).
  - **`closeness`:** Clamp $S^*$ to `floor(usable_smem / stage_bytes)` or decouple $(S_A, S_B)$.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `TMA-Asymmetric-AB-SplitRing` with `Cluster-DSMEM-TreeReduce-Multicast` (`cluster-dsmem-multicast-reduce/`) to combine TMA multicast broadcast with asymmetric circular prefetch.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 63 (TMA Async Bulk Tensor Prefetch):** `[Empirical Note — Promising]` `TMA-LittleLaw-Optimal-StageDepth` and `TMA-Asymmetric-AB-SplitRing` achieve `>= 85%` Tensor Core utilization with `0` SMEM overflows, `< 1e-13` FP64 parity, and `10` Lean 4.36.0 proofs (`tma-async-bulk-tensor-prefetch/`).
- **Wave 63:** `[Empirical Note — Not Promising / Falsified]` Synchronous $S=1$ loads (`>= 3.5x` slower), fixed $S=2$ double buffering (`>= 1.8x` slower), and overprovisioned $S=10$ rings (`228 KB` SMEM spill, `>= 2.0x` slower) are falsified (`tma-async-bulk-tensor-prefetch/`).
