# Ledger: Exact WGMMA (`64xNx16`) Warp-Group Producer-Consumer Scheduling
- **Directory:** `warp-group-wgmma-pipeline-sched/`
- **Audit Section(s):** `Wave 63 — Exact WGMMA (64xNx16) Warp-Group Producer-Consumer Scheduling`
- **Verification Contract:** `python3 warp-group-wgmma-pipeline-sched/verify.py` (`PASS`), `/usr/bin/lean warp-group-wgmma-pipeline-sched/proofs.lean` (`PASS`), `pytest -q warp-group-wgmma-pipeline-sched/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 63 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`WG-AsymReg-ProducerConsumer`** | `[PROMISING]` | `0` register spills (`64,512 <= 65,536` regs via `40/232/232` `setmaxnreg` split) across 1 TMA producer + 2 WGMMA consumer WGs. | Exact (`< 1e-13` FP64) | Requires Hopper/Blackwell `setmaxnreg` PTX support |
| **`WGMMA-InflightWaitGroup-DepthK`** | `[PROMISING]` | Cuts barrier stall cycles by `>= 85%` vs `wait_group 0`; `>= 3.0x` faster than D1, `>= 2.5x` faster than D2, `>= 3.0x` faster than D3. | Exact (`< 1e-13` FP64) | Optimal for `K >= 2` in-flight WGMMA groups per consumer WG |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving `64,512 <= 65,536` feasibility, `89,088` spill overflow, and `wait_group 2` zero-stall. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `D1-Uniform-RegAlloc-232-Spill`** | `[NOT PROMISING]` | Demands `89,088 > 65,536` registers (`23,552` overflow), causing `>= 3.0x` slowdown from local-memory register spills. | Exact baseline | Hard 65,536-register SM architectural ceiling |
| **Dead End D2: `D2-WGMMA-WaitGroup0-DrainSync`** | `[NOT PROMISING]` | Exposes `96–112` WGMMA pipeline stall cycles on every K-slice (`>= 2.5x` slower). | Exact | Eliminates async tensor-core instruction-level pipelining |
| **Dead End D3: `D3-Coarse-SyncThreads-Barriers`** | `[NOT PROMISING]` | CTA-wide `__syncthreads()` stalls producer TMA during consumer epilogue (`>= 3.0x` slower). | Exact | Destroys producer-consumer warp-specialization overlap |

## Reusable Verified Primitives (For Other Problems)
- **`eval_alg1_asym_reg_producer_consumer` & `eval_alg2_inflight_waitgroup_depth_k`** (`warp-group-wgmma-pipeline-sched/simulator.py`): Hopper/Blackwell `setmaxnreg` + `wgmma.wait_group K` warp-group schedulers.
- **Lean 4.36.0 WGMMA Scheduling Theorems (`warp-group-wgmma-pipeline-sched/proofs.lean`)**: 10 zero-dependency theorems (`asym_reg_40_232_fits_sm_regfile`, `setmaxnreg_reclaims_24576_regs`, `wait_group_2_achieves_zero_stall`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Uniform `232` regs/thread register allocation across 3 warpgroups (`384` threads) without `setmaxnreg`.
  - **`breaks_at`:** `384 * 232 = 89,088 > 65,536` SM registers (`23,552`-register overflow), triggering local-memory spills and `>= 3.0x` slowdown.
  - **`salvage`:** `232` regs/thread is the exact sweet spot for consumer WGMMA accumulators.
  - **`closeness`:** Apply `setmaxnreg.dec 40` to the TMA producer WG to fit at `64,512 <= 65,536` registers.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D2 — Issuing `wgmma.wait_group.sync.aligned 0` after each `64xNx16` WGMMA instruction.
  - **`breaks_at`:** Exposes `96–112` cycles of pipeline drain latency per K-slice (`>= 2.5x` slower than depth-K overlap).
  - **`salvage`:** `wait_group 0` is needed only once at the end of the K-loop before epilogue writeback.
  - **`closeness`:** Keep `K >= 2` WGMMA groups in flight inside the K-loop.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D3 — Synchronizing producer and consumer warpgroups via CTA-wide `__syncthreads()`.
  - **`breaks_at`:** Serializes producer TMA fetches with consumer epilogue and WGMMA drain (`>= 3.0x` slower).
  - **`salvage`:** Warp-specialized role separation remains valid.
  - **`closeness`:** Replace `__syncthreads()` with per-stage `mbarrier.arrive` / `mbarrier.try_wait`.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `WGMMA-InflightWaitGroup-DepthK` with `TMA-LittleLaw-Optimal-StageDepth` (`tma-async-bulk-tensor-prefetch/`) for end-to-end persistent Hopper/Blackwell GEMM scheduling.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 63 (WGMMA Warp-Group Pipeline Scheduling):** `[Empirical Note — Promising]` `WG-AsymReg-ProducerConsumer` and `WGMMA-InflightWaitGroup-DepthK` eliminate register spills (`64,512 <= 65,536` regs) and cut barrier stall by `>= 85%` with `< 1e-13` FP64 parity and `10` Lean 4.36.0 proofs (`warp-group-wgmma-pipeline-sched/`).
- **Wave 63:** `[Empirical Note — Not Promising / Falsified]` Uniform 232-reg allocation (`89,088 > 65,536` spill, `>= 3.0x` slower), `wait_group 0` drain (`>= 2.5x` slower), and `__syncthreads()` barriers (`>= 3.0x` slower) are falsified (`warp-group-wgmma-pipeline-sched/`).
