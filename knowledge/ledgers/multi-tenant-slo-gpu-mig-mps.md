# Ledger: Multi-Tenant GPU Spatial/Temporal Sharing (MIG, CUDA MPS, Time-Slicing) Under Strict p99 SLOs
- **Directory:** `multi-tenant-slo-gpu-mig-mps/`
- **Audit Section(s):** `Wave 21 / Section 4.6`
- **Verification Contract:** `python3 multi-tenant-slo-gpu-mig-mps/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `HybMIG-MPS-Gate` (`3g.40gb` MIG Decode + `4g.40gb` Gated MPS Embed/Prefill) | `[PROMISING]` | Consolidates 3 tenants onto `1` H100 (`3.0x` fewer GPUs, **2.51x** higher utilization vs Dedicated `60.1%` vs `23.9%`) with `100.0%` Decode SLO (`8.89 ms <= 25 ms`) and `100.0%` Embed SLO (`17.43 ms <= 30 ms`), lifting Prefill throughput **+64.8%** (`8.57` vs `5.20 req/s`) and utilization `+7.8 pp` over Static-MIG. | Yes (exact 7-slice conservation + 8 Lean 4 `Init` theorems) | Requires Decode footprint `<= 40 GB` (`3g.40gb` slice) and active admission throttling (`prefill_bw_cap <= 0.45`) on the shared `4g` MPS domain. |
| `Static-MIG-3g2g2g` (Fully Hardware-Isolated Static MIG) | `[MIXED]` | `100.0%` Decode SLO (`8.89 ms`) and `100.0%` Embed SLO (`12.43 ms`) on `1` GPU, but rigid `2g/2g` slicing strands `60%` idle Embedding ticks, starving Prefill to `5.20 req/s` (`-39.3%` vs `HybMIG-MPS-Gate`) and capping utilization at `52.3%`. | Yes (exact 7-slice MIG model) | Optimal only when all co-located tenants have constant `~100%` duty cycles with no demand shift. |
| `Temporal-TimeSlice` (`20 ms` Quantum + `1.5 ms` Ctx Switch) | `[NOT PROMISING]` | Burst preemption inflates Decode p99 TPOT to `37.01 ms` (**65.4% SLO attainment**, **4.16x worse** than `HybMIG-MPS-Gate` `8.89 ms`). | Yes (Lean 4 Thm 4 worst-case bound) | Any quantum $Q \ge 15\text{ ms}$ with competing bursty prefill exceeds `25 ms` TPOT SLO. |
| `Uncapped-CUDA-MPS` (Shared HBM3/L2 Without Isolation) | `[NOT PROMISING]` | Noisy-neighbor Prefill bursts (`76%–86%` HBM share + `1.6x` L2 thrash) spike Decode p99 TPOT to `46.53 ms` (**70.3% SLO attainment**, **5.23x worse** than `HybMIG-MPS-Gate`). | Yes (Lean 4 Thm 3 contention bound) | CUDA MPS SM caps do not isolate HBM3 memory channels or L2 cache lines. |
| Static `7x1g.10gb` MIG on Large Models (`16–70 GB`) | `[NOT PROMISING]` | `0/7` feasible slices (`100%` OOM) for `70B FP8` (`70 GB`) and `8B BF16` (`16 GB`) despite `70 GB` aggregate partitioned HBM. | Yes (Lean 4 Thm 2 fragmentation bound) | Hard per-slice `10.0 GB` HBM ceiling prevents hosting any model with footprint `> 10.0 GB`. |
| `HybMIG-MPS-Ungated` (`3g` MIG + Ungated `4g` MPS Ablation) | `[NOT PROMISING]` | Keeps Decode at `8.89 ms` (`100%` SLO) but allows Prefill bursts to blow Embedding p99 to `52.34 ms` (**66.2% SLO attainment** vs `17.43 ms` / `100.0%` gated). | Yes (ablation + Lean 4 Thm 5) | Proves hardware MIG alone is insufficient for the shared `4g` tier without dynamic HBM/L2 admission gating. |

## Reusable Verified Primitives (For Other Problems)
- **H100 7-Slice MIG Capacity & Placement Validator**: `H100GPUFabric.validate_mig_partition` and `check_model_placement_on_mig` in `multi-tenant-slo-gpu-mig-mps/gpu_fabric.py` + `mig_slice_capacity_conservation` / `mig_1g_large_model_infeasibility` (`proofs.lean`).
- **Dynamic HBM/L2 MPS Admission Gate (`HybMIG-MPS-Gate`)**: `run_hybmig_mps_gate` in `multi-tenant-slo-gpu-mig-mps/schedulers.py` + `mps_admission_gate_slo_guarantee` (`proofs.lean`), bounding concurrent background HBM share to preserve strict p99 SLOs while reclaiming idle capacity.
- **Noisy-Neighbor MPS Contention & Temporal Preemption Bounds**: Lean 4 Theorems 3 and 4 (`proofs.lean`) providing exact SLO-violation cliffs for spatial MPS and temporal time-slicing.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Temporal GPU time-slicing (`20 ms` quantum, `1.5 ms` context switch) co-locating latency-critical Decode with bursty Prefill.
  - **`breaks_at`:** Competing burst quantum $Q + C + S_{\text{dec}} > 25.0\text{ ms}$ SLO (`20.0 + 1.5 + 4.0 = 25.5 ms` for 1 competitor; `37.01 ms` p99 TPOT, `65.4%` SLO attainment).
  - **`salvage`:** Context-switch latency accounting and full-GPU burst execution when no latency-critical tenant is present.
  - **`closeness`:** Viable only for pure batch/offline jobs with SLOs `> 200 ms`, or with sub-millisecond hardware preemption (`Q <= 2 ms`, `C <= 0.1 ms`).
- **`kind`:** `regime_inversion`
  - **`strategy`:** Uncapped spatial CUDA MPS (SM-percentage caps only) co-locating HBM-bound Decode with bursty Prefill.
  - **`breaks_at`:** Background Prefill HBM bandwidth share $\rho_{\text{bg}} \ge 0.72$ with `1.6x` L2 cache thrashing, pushing Decode p99 TPOT to `46.53 ms` (`70.3%` SLO attainment, `5.23x` worse than `HybMIG-MPS-Gate`).
  - **`salvage`:** Elastic spatial work conservation inside a non-decode domain when paired with an explicit HBM/L2 admission gate.
  - **`closeness`:** Revived by isolating Decode onto a dedicated hardware MIG slice (`3g.40gb`) and applying bandwidth throttling (`prefill_bw_cap <= 0.45`) on the shared `4g.40gb` MPS domain.
- **`kind`:** `known_barrier`
  - **`strategy`:** Maximally fine-grained static `7x1g.10gb` MIG partitioning for multi-tenant LLM hosting.
  - **`breaks_at`:** Any model footprint $M_{\text{model}} > 10.0\text{ GB}$ (`8B BF16 = 16 GB`, `70B FP8 = 70 GB`) suffers `100%` OOM placement failure (`0/7` feasible slices) despite `70 GB` aggregate HBM.
  - **`salvage`:** `1g.10gb` slices remain effective strictly for small encoders/classifiers (`<= 8 GB` footprint).
  - **`closeness`:** Revived by coarse asymmetric MIG (`3g.40gb + 4g.40gb`) for 8B–32B models, or multi-GPU TP for 70B+ models.
- **`kind`:** `false_step`
  - **`strategy`:** Hybrid `3g` MIG + ungated `4g` CUDA MPS without dynamic HBM/L2 admission throttling (`HybMIG-MPS-Ungated`).
  - **`breaks_at`:** Concurrent Prefill burst (`rho_bg = 0.76..0.86`) on the shared `4g` slice inflates Embedding p99 latency to `52.34 ms` (`> 30.0 ms` SLO, `66.2%` SLO attainment).
  - **`salvage`:** `3g.40gb` Decode isolation remains 100% intact (`8.89 ms`).
  - **`closeness`:** Fixed directly by adding the `prefill_bw_cap = 0.45` admission gate (`17.43 ms` Embedding p99, `100.0%` SLO).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `HybMIG-MPS-Gate` to multi-GPU `NVL8` / `NVL72` nodes with dynamic live MIG re-partitioning across diurnal traffic shifts (draining and resizing `3g+4g` $\leftrightarrow$ `7g` during off-peak batch windows).
- [ ] Integrate hardware-level L2 cache partitioning / Green Contexts (Blackwell/B200) to tighten `mps_gated_l2_factor` from `1.12x` toward `1.02x`.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.6:** `[Empirical Note — Promising]` `HybMIG-MPS-Gate` (`3g.40gb` hardware-isolated MIG Decode + `4g.40gb` bandwidth-throttled MPS Embed/Prefill) consolidates 3 tenants onto `1` H100 GPU (`3.0x` GPU reduction, `60.1%` vs `23.9%` Dedicated utilization) with `100.0%` Decode (`8.89 ms`) and Embedding (`17.43 ms`) SLO attainment and `+64.8%` higher Prefill throughput than rigid Static MIG (`multi-tenant-slo-gpu-mig-mps/`).
- **Section 4.6:** `[Empirical Note — Not Promising / Falsified]` Temporal time-slicing (`37.01 ms` Decode p99, `65.4%` SLO) and uncapped CUDA MPS (`46.53 ms` Decode p99, `70.3%` SLO) fail latency-critical Decode SLOs under Prefill bursts, while `7x1g.10gb` MIG suffers `100%` OOM fragmentation on models `> 10 GB` (`multi-tenant-slo-gpu-mig-mps/`).
