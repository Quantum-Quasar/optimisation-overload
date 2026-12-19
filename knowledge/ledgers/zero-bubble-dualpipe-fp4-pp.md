# Ledger: Zero-Bubble Bidirectional DualPipe + FP4/FP8 Activation-Checkpointed Pipeline Parallelism at 100K-GPU Scale
- **Directory:** `zero-bubble-dualpipe-fp4-pp/`
- **Audit Section(s):** `Wave 27-28 — Frontier PP Scaling (Sec 4.6.1 / Sec 4.5 / 100K-GPU Pareto)`
- **Verification Contract:** `python3 zero-bubble-dualpipe-fp4-pp/verify.py` (`PASS`), `/usr/bin/lean zero-bubble-dualpipe-fp4-pp/proofs.lean` (`PASS`), `pytest -q zero-bubble-dualpipe-fp4-pp/` (`11 passed`)
- **Last Updated:** Loop 1 / Wave 27-28 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`DualPipe-FP4-Pareto` (V-Shape DualPipe + Selective MXFP4-16/FP8 Tiering + W-Deferral + FP8 P2P)** | `[PROMISING]` | At `102,400` GPUs (`PP=16, M=64`): `72.50 GB` peak HBM (fits `80 GB`; `2.06×` lower than `DualPipe-BF16`'s `149.00 GB`, `1.77×` lower than `1F1B-BF16`'s `128.00 GB`) at `58.13%` MFU (`+6.27 pp` vs `1F1B-BF16`). At `PP=64, M=128`: `31.50 GB` (`2.60×` lower than `DualPipe-BF16`) and `53.56%` MFU (`+3.70 pp` vs `DualPipe-BF16`, `+17.41 pp` vs `1F1B-BF16`). Interior `MXFP4-16+Had` gives `19.73 dB` SQNR & `0.99471` grad cosine (`FP8` boundary: `34.51 dB`, `0.99982`). | Exact DAG (`0` violations across `3*M*P` ops) + deterministic `seed=42` | Pareto-optimal when `HBM_cap >= 55–80 GB`; under extreme `<30–52 GB` caps, transition to `SlackAbsorb-100K-CoOpt` |
| **`SlackAbsorb-100K-CoOpt` (MXFP4-16 P2P + Slack-Budgeted Selective Bottleneck Recomputation)** | `[PROMISING]` | Strictly dominates `Recompute-All DualPipe` on BOTH HBM and MFU at `PP=16` (`42.33` vs `48.00 GB`, `52.90%` vs `44.44%` MFU, `+8.46 pp`) and `PP=32` (`24.54 GB` fits `30 GB` vs `30.12 GB` OOM, `52.69%` vs `44.12%` MFU, `+8.57 pp`); at `PP=64` fits `22 GB` cap (`21.52 GB`) at `48.01%` MFU (`+10.73 pp` vs `37.28%`). | Exact DAG (`0` violations) + exact sweep-line HBM | Optimal under tight HBM budgets (`22–52 GB`) where even pure MXFP4-16 exceeds capacity |
| **Pure Lean 4.36.0 Core Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) verified by `/usr/bin/lean`, proving exact `32/9×` MXFP4 compression, strict 5-tier HBM ordering, `2×` V-shape weight savings, P2P comm-hiding restoration at `PP=64`, and `4/3×` compute inflation of `Recompute-All`. | Exact (formal machine-checked proofs) | Unconditional over exact integer/natural schedule and format arithmetic |
| **Dead End D1: Naive Uniform FP4-E2M1 Activation Checkpointing (No Block-16 Hadamard / No Boundary FP8)** | `[NOT PROMISING]` | Collapses SQNR to `11.06 dB` (`-8.67 dB` vs `MXFP4-16+Had`), `28.00%` rel L2 error (`2.71×` worse than `10.32%`), and backward gradient cosine drops to `0.96219` on `±10σ` outlier channels. | Exact deterministic simulation (`seed=42`) | Breaks on any Transformer layer with persistent `>=10σ` outlier channels |
| **Dead End D2: Full Activation Recomputation Inside DualPipe (`Recompute-All DualPipe`)** | `[NOT PROMISING]` | Adds `+1.0× T_F` to every backward step (`4/3×` compute inflation), exploding effective overhead to `27.27%–39.18%` and collapsing MFU to `44.44%` (`PP=16`) / `44.12%` (`PP=32`) / `37.28%` (`PP=64`) — strictly dominated by `SlackAbsorb-100K-CoOpt`. | Exact DAG + Lean Theorem 8 | Breaks in any balanced `T_F ~= T_B ~= T_W` DualPipe schedule |
| **Dead End D3: Deep Unquantized BF16 P2P Pipeline at 100K-GPU Scale (`PP=64` over Inter-Rail IB)** | `[NOT PROMISING]` | Inter-rail IB P2P latency exceeds `T_F` compute-hiding slack, inflating `1F1B-BF16` bubble to `41.02%` (`36.15%` MFU) and `DualPipe-BF16` bubble to `18.65%` (`49.86%` MFU, `-8.80 pp` collapse vs `PP=16`). | Exact DAG + Lean Theorem 7 | Breaks at `PP >= 64` across multi-SU fat-tree IB links whenever `T_p2p_bf16 > T_F` |

## Reusable Verified Primitives (For Other Problems)
- **`_run_event_scheduler` & `verify_dag_schedule`** (`zero-bubble-dualpipe-fp4-pp/pipeline_sim.py`): $O(MP \log(MP))$ exact discrete-event pipeline DAG scheduler and independent post-hoc verifier checking zero $F/B/W$ dependency violations, rank serialization, synchronous SGD completeness, and exact sweep-line peak activation HBM.
- **`quantize_fp4_e2m1_block` & `quantize_fp8_e4m3_block`** (`zero-bubble-dualpipe-fp4-pp/quant_pareto.py`): Deterministic OCP FP4-E2M1 + UE4M3 + Block-16 Hadamard and FP8-E4M3 activation quantization codecs.
- **Lean 4.36.0 Pipeline & FP4 Compression Theorems (`zero-bubble-dualpipe-fp4-pp/proofs.lean`)**: 10 reusable zero-dependency theorems (`mxfp4_16_exact_compression_ratio`, `activation_hbm_tier_strict_order`, `p2p_mxfp4_restores_comm_hiding`, `recompute_all_compute_inflation`, `slack_absorbed_recompute_zero_penalty`, etc.).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D1 — Quantize all stored pipeline activations uniformly to raw FP4-E2M1 with coarse block scales and no Hadamard rotation or boundary-stage FP8 protection.
  - **`breaks_at`:** On `±10σ` persistent outlier channels (`seed=42`), activation SQNR collapses to `11.06 dB` (`-8.67 dB` below `MXFP4-16+Had`'s `19.73 dB`), relative L2 error jumps `2.71×` to `28.00%`, and backward weight-gradient cosine similarity degrades to `0.96219`.
  - **`salvage`:** FP4-E2M1 bit-width (`4.5` bits/elem with UE4M3 block-16 scale) is fully viable once paired with block-16 Hadamard rotation (`19.73 dB` SQNR, `0.99471` grad cosine) and FP8 boundary-stage protection.
  - **`closeness`:** Only works on Gaussian activations with zero outlier channels (`kurtosis ~= 3`) or inference-only forward passes.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D2 — Eliminate DualPipe activation HBM pressure by applying full layer recomputation (`Recompute-All DualPipe`) on every stage.
  - **`breaks_at`:** Recomputing forward during every backward step increases total compute by exact `4/3×` (`+33.33%`, Lean Theorem 8), driving effective overhead to `27.27%–39.18%` and dropping 100K-GPU MFU to `44.44%` (`PP=16`), `44.12%` (`PP=32`), and `37.28%` (`PP=64`) — strictly dominated by `SlackAbsorb-100K-CoOpt` (`+8.46` to `+10.73 pp` higher MFU at equal or lower HBM).
  - **`salvage`:** Selective recomputation (`RECOMPUTE_FP4`) applied ONLY to peak-memory bottleneck ranks inside `W`-deferral slack preserves high MFU while meeting strict HBM caps.
  - **`closeness`:** Only justifiable when HBM capacity is `<20 GB/GPU` (`PP=64` extreme memory wall) where even `RECOMPUTE_FP4` on all interior stages cannot fit.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D3 — Scale pipeline parallelism to `PP=64` on a 102,400-GPU cluster using unquantized BF16 inter-stage P2P transfers across 3-tier IB-800G fat-tree rails.
  - **`breaks_at`:** Cross-SU rail congestion drives `T_p2p_bf16` above per-stage compute-hiding slack (`T_F`), inflating `1F1B-BF16` bubble fraction to `41.02%` (`36.15%` MFU) and `DualPipe-BF16` bubble fraction to `18.65%` (`49.86%` MFU, `-8.80 pp` below `PP=16`).
  - **`salvage`:** Deep `PP=64` remains viable once inter-stage P2P payloads are quantized to FP8 (`2×`) or MXFP4-16 (`3.556×`), restoring comm-hiding (`DualPipe-FP4-Pareto` recovers `53.56%` MFU at `31.50 GB` HBM).
  - **`closeness`:** Revivable without P2P quantization only on optical/all-to-all NVLink fabrics where inter-stage P2P latency stays `< 0.5 × T_F` across all 64 stages.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `DualPipe-FP4-Pareto` with `fp4-nvlink5-moe-alltoall` to verify joint MoE EP All-to-All + PP P2P overlap on 100K-GPU clusters.
- [ ] Extend `SlackAbsorb-100K-CoOpt` to heterogeneous straggler ranks (thermal/DVFS slowdown on a subset of SUs).

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.6.1 / 4.5:** `[Empirical Note — Promising]` `DualPipe-FP4-Pareto` (V-shape DualPipe + selective MXFP4-16/FP8 activation tiering + FP8 P2P) fits 1.2T-param 102,400-GPU training into `72.50 GB` HBM (`2.06×` below `DualPipe-BF16`) at `58.13%` MFU (`PP=16, M=64`), while `SlackAbsorb-100K-CoOpt` strictly dominates `Recompute-All DualPipe` by `+8.46` to `+10.73 pp` MFU under tight `22–52 GB` HBM caps (`zero-bubble-dualpipe-fp4-pp/`).
- **Section 4.6.1:** `[Empirical Note — Not Promising / Falsified]` Naive uniform FP4 activation checkpointing (`11.06 dB` SQNR, `28.0%` rel L2 on `±10σ` outliers), `Recompute-All DualPipe` (`4/3×` compute inflation, `-8.46 pp` MFU), and unquantized BF16 P2P at `PP=64` (`18.65%–41.02%` bubble collapse) are falsified with exact DAG simulations and Lean 4.36.0 proofs (`zero-bubble-dualpipe-fp4-pp/`).
