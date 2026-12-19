# `multi-tenant-slo-gpu-mig-mps` — Multi-Tenant GPU Spatial/Temporal Sharing (MIG, CUDA MPS, Time-Slicing) Under Strict p99 SLOs

**Wave 21 Research Lab** (`optimisation-overload`)

## Problem Statement

Production AI serving clusters co-locate three heterogeneous tenant classes on H100/B200 GPUs:
1. **Tenant A — Latency-Critical Decode** (`8B FP8`, `p99 TPOT SLO <= 25.0 ms`, HBM3 bandwidth-bound)
2. **Tenant B — Latency-Critical Embedding** (`1.2 GB` encoder, `p99 SLO <= 30.0 ms`, `40%` active duty cycle)
3. **Tenant C — Bursty Prefill / Batch** (`2K–8K` prompt bursts, `35%` burst probability, heavy HBM3/L2 thruster)

Dedicated GPUs waste `>75%` capacity; temporal time-slicing and uncapped CUDA MPS violate Decode p99 SLOs under Prefill bursts; and rigid Static MIG (`3g+2g+2g`) strands idle Embedding capacity while `7x1g.10gb` MIG fragments large `16–70 GB` models into `100%` OOM failure.

## Compared Mechanisms

1. **`Dedicated-Unshared`**: 3 separate H100 GPUs (1 per tenant).
2. **`Temporal-TimeSlice`**: 1 H100 GPU with `20.0 ms` quantum + `1.5 ms` context-switch preemption.
3. **`Uncapped-CUDA-MPS`**: 1 H100 GPU with spatial CUDA MPS (SM caps only, shared HBM3/L2).
4. **`Static-MIG-3g2g2g`**: 1 H100 GPU partitioned statically into `3g.40gb` (Decode) + `2g.20gb` (Embed) + `2g.20gb` (Prefill).
5. **`HybMIG-MPS-Gate` (Novel)**: 1 H100 GPU partitioned into `3g.40gb` hardware-isolated MIG (Decode) + `4g.40gb` MIG running bandwidth-throttled CUDA MPS (`prefill_bw_cap = 0.45` dynamic L2/HBM admission gate) for Embedding + Prefill.

## Headline Quantitative Results (H100-80GB SXM, 1,000 Ticks, `seed = 42`)

| Policy | GPUs | Decode p99 (SLO `<=25 ms`) | Embed p99 (SLO `<=30 ms`) | Prefill Throughput | Eff GPU Util | All SLOs Met? |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `Dedicated-Unshared` | `3` | `4.04 ms` (`100.0%`) | `3.91 ms` (`100.0%`) | `18.01 req/s` | `23.9%` | Yes |
| `Temporal-TimeSlice` | `1` | `37.01 ms` (`65.4%`) | `25.39 ms` (`100.0%`) | `17.36 req/s` | `49.5%` | **No** |
| `Uncapped-CUDA-MPS` | `1` | `46.53 ms` (`70.3%`) | `16.10 ms` (`100.0%`) | `15.34 req/s` | `53.1%` | **No** |
| `Static-MIG-3g2g2g` | `1` | `8.89 ms` (`100.0%`) | `12.43 ms` (`100.0%`) | `5.20 req/s` | `52.3%` | Yes |
| **`HybMIG-MPS-Gate`** | **`1`** | **`8.89 ms` (`100.0%`)** | **`17.43 ms` (`100.0%`)** | **`8.57 req/s`** (**+64.8% vs MIG**) | **`60.1%`** (**2.51x vs Ded**) | **Yes** |

## Machine-Checked Lean 4 Proofs (`proofs.lean`)

8 pure Lean 4 `Init` theorems (ZERO `import Mathlib`, ZERO `sorry`, ZERO custom `axiom`s) formalizing H100 7-slice MIG capacity conservation, `7x1g.10gb` large-model fragmentation infeasibility, uncapped MPS bandwidth-contention latency inflation, temporal time-slicing worst-case p99 bound, dynamic MPS admission-gate SLO guarantee, hybrid utilization dominance over Static MIG, hybrid consolidation dominance over Dedicated GPUs, and MIG hardware-isolation zero-interference invariance.

## Reproduction Commands

```bash
$HOME/.elan/bin/lean multi-tenant-slo-gpu-mig-mps/proofs.lean
python3 multi-tenant-slo-gpu-mig-mps/verify.py
python3 -m pytest multi-tenant-slo-gpu-mig-mps/
```
