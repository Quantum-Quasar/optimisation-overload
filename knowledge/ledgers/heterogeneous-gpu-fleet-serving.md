# Ledger: Heterogeneous GPU Fleet Serving (B200 + H100 + A100 / L40S)
- **Directory:** `heterogeneous-gpu-fleet-serving/`
- **Audit Section(s):** `Section 4.2.5 (Heterogeneous Disaggregated PD & Pipeline-Parallel Serving)`
- **Verification Contract:** `python3 heterogeneous-gpu-fleet-serving/verify.py` (`PASS`)
- **Last Updated:** Wave 22, 7-Loop Extension 5/7 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `HeteroPP-DP` (Exact Minimax Non-Uniform PP Layer Partitioning) | `[PROMISING]` | **4.45×** throughput speedup over Uniform-PP on `B200+H100+L40S` (`391.3 -> 1,741.5 tok/s`; splits `53/22/5`; B200 idle `88.2% -> 10.9%`) and **2.10×** on `B200+H100+A100` (`913.0 -> 1,913.4 tok/s`; splits `48/20/12`; B200 idle `72.5% -> 0.9%`) | Exact discrete minimax (`0.0 ms` gap vs exhaustive search over `L=80`); Lean 4 proved | Degrades if fast tier hits VRAM cap $M_k^{\max}$ before proportional share or if inter-stage links are WAN-latency dominated |
| `HeteroPD-MILP-Flow` + `KVFlow-Router` (Comparative-Advantage Heterogeneous PD + Link-Aware Routing) | `[PROMISING]` | **100.0% Joint SLO** on mixed production traffic (Chat + 4K Reasoning + 64K RAG); slashes `$/1M` goodput tokens by **34.3%** vs Homogeneous H100-Only (`$2.435 -> $1.599/1M`, **+52.3%** `tok/s/$`) and **26.6%** vs Homogeneous B200-Only (`$2.179 -> $1.599/1M`, **+36.3%** `tok/s/$`) | Exact MILP (`mip_rel_gap=0.0`) + bit-exact discrete-event sim (`seed=42`); Lean 4 proved | Requires `TP=4` on depreciated A100 decode to clear 70B FP8 weight-read floor (`~27.3 ms` at `TP=2`) and pipelined RDMA/IB KV transfer for `>=16K` prompts |
| D1: Naive Uniform-PP Split Across Heterogeneous GPUs (`B200+H100+L40S`) | `[NOT PROMISING]` | **4.45×** throughput collapse (`40.893 ms` vs `9.187 ms` bottleneck); **88.2%** idle waste on B200 (`72.5%` on `B200+H100+A100`) | Exact roofline + Lean 4 Theorem 1 | Bottlenecked strictly by slowest stage (`max(l*c_fast, l*c_slow) = l*c_slow`) |
| D2: Placing Long-Context 64K Prefill on Low-FLOPS Depreciated L40S | `[NOT PROMISING]` | **0.0% SLO** (`TTFT p99 = 31,731.6 ms`, `2.88×` above 11s SLO; `0.0 tok/s` goodput) vs **100.0% SLO** (`7,021.4 ms`, **4.52×** faster) on B200 Prefill -> A100 Decode control | Bit-exact discrete-event sim (`seed=42`) | Quadratic causal attention + 64K linear FLOPs exceed L40S TFLOPS even at zero queueing wait |
| D3: Naive Round-Robin Routing Across Heterogeneous Replicas | `[NOT PROMISING]` | **10.65×** TTFT p99 inflation (`1,692.7 -> 18,022.8 ms`), **2.12×** TPOT p99 regression (`23.4 -> 49.7 ms`), Joint SLO drops `100.0% -> 81.4%`, `$/1M` inflates `+21.1%` | Bit-exact discrete-event sim + Lean 4 Theorem 6 | Equal split overloads slow tier (`r > mu_slow`) while aggregate capacity `mu_fast + mu_slow >= 2r` has spare headroom |
| D4: Link-Oblivious Cross-Tier KV Transfer (Blocking 100G Eth / PCIe) | `[NOT PROMISING]` | Joint SLO collapses **81.1% -> 37.1%** (`-44.0pp`), TTFT p99 inflates **2.46×** (`1,928.1 -> 4,735.9 ms`), goodput drops **2.17×** (`492.5 -> 227.1 tok/s`), `$/1M` explodes **2.17×** (`$31.36 -> $68.01`) | Bit-exact discrete-event sim + Lean 4 Theorem 7 | Blocking `5.24 GB` (16K BF16-KV) over 100G Eth (`11.5 GB/s`) serializes NIC queues and breaches TTFT SLO |

## Reusable Verified Primitives (For Other Problems)
- **`hetero_pp_dp_partition` (`heterogeneous-gpu-fleet-serving/algorithms.py`)**: Exact $O(K \log(L \max c_k))$ parametric binary-search + swap-polish discrete minimax layer partitioner respecting per-stage VRAM caps $M_k^{\max}$ and inter-stage communication overhead $\tau_k^{\text{comm}}$ (proved globally exact via Lean 4 Theorem 8 `heteropp_capacity_feasibility_monotonicity`).
- **`solve_hetero_pd_milp` (`heterogeneous-gpu-fleet-serving/algorithms.py`)**: Exact MILP fleet pool & cross-tier KV-bandwidth-constrained flow optimizer (`scipy.optimize.milp`, `mip_rel_gap=0.0`) automatically discovering Ricardo comparative-advantage role specialization across arbitrary GPU tiers and workload mixes.
- **`KVFlowRouter` (`heterogeneous-gpu-fleet-serving/algorithms.py`)**: Online SLO-, load-, VRAM-, and NIC-queue-aware `(Prefill, Decode)` pair selector supporting layer-wise pipelined KV overlap.
- **Role-Aware TP Floor Rule (`role_tp_for_tier`, `heterogeneous-gpu-fleet-serving/hardware_tiers.py`)**: Quantifies the exact decode weight-read latency floor on depreciated lower-BW GPUs (e.g., `70B FP8` on `A100 TP=2` hits `27.3 ms` base weight read -> `246.7 tok/s/$` at 35 ms SLO, whereas `A100 TP=4` halves weight read to `~14 ms` -> `830–895 tok/s/$`, unlocking `2.0×` higher `tok/s/$` than H100).
- **8 Pure Lean 4.36.0 Core Theorems (`heterogeneous-gpu-fleet-serving/proofs.lean`)**: Machine-checked algebraic & order-theoretic bounds (`uniform_pp_straggler_dominance`, `nonuniform_pp_strict_dominance`, `hetero_pd_comparative_advantage_gain`, `slo_feasible_fleet_throughput_additivity`, `hetero_fleet_cost_per_token_dominance`, `round_robin_hetero_queue_instability`, `kv_transfer_ttft_slo_violation`, `heteropp_capacity_feasibility_monotonicity`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** D1 — Uniform pipeline-parallel layer split (`27/27/26`) across heterogeneous `B200 + H100 + L40S` (or `A100`) stages.
  - **`breaks_at`:** Any tier-speed ratio $c_{\text{slow}}/c_{\text{fast}} > 1$; at `B200/L40S` (`9.26×` HBM BW ratio), uniform split caps pipeline throughput at `391.3 tok/s` (`4.45×` below `HeteroPP-DP`) and wastes `88.2%` of B200 cycles.
  - **`salvage`:** Pipeline stage communication model and VRAM cap estimator `stage_max_layers` remain directly reusable inside `HeteroPP-DP`.
  - **`closeness`:** Only viable when all pipeline stages have matched effective memory bandwidth (within `<10%`) and matched VRAM capacity.
- **`kind`:** `regime_inversion`
  - **`strategy`:** D2 — Placing long-context 64K prefill on low-FLOPS depreciated L40S (`$0.80/hr`, high nominal `TFLOPS/$`) to save frontier GPU cost.
  - **`breaks_at`:** `prompt_len >= 32K–64K` with `TTFT SLO <= 11s`; single-prompt causal attention + linear projection on `L40S TP=2` (`689 eff. TFLOPS`) takes `~21.5s` even at zero queue wait, collapsing 64K SLO to `0.0%` (`TTFT p99 = 31,731.6 ms`).
  - **`salvage`:** L40S remains highly cost-effective (`$0.80/hr`, `916 TFLOPS/$`) for short-context (`1K–4K`) prefill where latency fits cleanly inside `550–1400 ms` TTFT SLOs.
  - **`closeness`:** Revivable only for offline/batch prefill with relaxed `TTFT SLO > 35s`, or via `TP>=8` / `CP>=4` parallelism (which is blocked by L40S PCIe/100G Eth interconnect).
- **`kind`:** `counterexample`
  - **`strategy`:** D3 — Naive round-robin request dispatch across heterogeneous Prefill/Decode replicas (`B200 + H100 + L40S` prefill, `H100 + A100 + L40S` decode).
  - **`breaks_at`:** Whenever per-replica arrival share $r = \lambda / M$ exceeds the slowest replica's service rate $\mu_{\text{slow}}$ (`mu_slow < r <= (mu_fast + mu_slow)/2`, Lean 4 Theorem 6); inflates TTFT p99 by `10.65×` (`1,692.7 -> 18,022.8 ms`) and cuts SLO `100.0% -> 81.4%`.
  - **`salvage`:** Zero-state dispatch overhead is negligible, motivating lightweight state tracking in `KVFlowRouter`.
  - **`closeness`:** Valid only for homogeneous replica pools with identical hardware speed and interconnect bandwidth.
- **`kind`:** `hardware_wall`
  - **`strategy`:** D4 — Link-oblivious cross-tier KV transfer (routing B200 prefill to cheaper L40S decode over blocking 100G Eth `11.5 GB/s` without KV-link gating or pipelining).
  - **`breaks_at`:** `16K+` prompts with BF16 KV (`5.24 GB/req`) at `>= 2.0 rps` over 100G Eth (`~460 ms` blocking transfer per request -> NIC queue serialization); collapses SLO from `81.1%` to `37.1%` and inflates TTFT p99 by `2.46×`.
  - **`salvage`:** Cross-tier disaggregated PD remains profitable when paired with FP8/MLA KV compression (`2×–4.7×` smaller KV) and layer-wise pipelined KV transfer over `200G–400G IB` (`KVFlowRouter`).
  - **`closeness`:** Revivable on 100G Eth only for short prompts (`<= 2K` tokens) or MLA-compressed KV caches (`<= 0.5 GB/req`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `HeteroPD-MILP-Flow` with online diurnal rolling-horizon re-solving (composing with `disaggregated-pd-routing` dynamic P:D migration) to handle 3-phase traffic shifts without pool stranding.
- [ ] Compose `HeteroPP-DP` with rack-level power shifting (`e2e-inference-stack-sim` `Rack-PD-PowerShift`) when mixing high-TDP B200 (`1000W`) and low-TDP L40S (`350W`) in the same power-capped data center row.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.2.5:** `[Empirical Note — Promising]` Mixing frontier B200/H100 with depreciated A100/L40S via `HeteroPD-MILP-Flow` + `KVFlow-Router` hits `100.0%` Joint SLO on mixed production traffic while cutting `$/1M` tokens by `34.3%` vs Homogeneous H100-Only (`+52.3% tok/s/$`) and `26.6%` vs Homogeneous B200-Only (`+36.3% tok/s/$`). Exact minimax `HeteroPP-DP` speeds up heterogeneous `B200+H100+L40S` pipelines by `4.45×` over uniform splitting (`0` gap vs exhaustive search, 8 Lean 4.36.0 core theorems verified).
- **Section 4.2.5:** `[Empirical Note — Not Promising / Falsified]` Four naive heterogeneous serving patterns are falsified: uniform PP layer splits (`4.45×` loss, `88.2%` B200 idle), 64K prefill on L40S (`0.0%` SLO, `31.7s` TTFT p99), round-robin routing across mixed tiers (`10.65×` TTFT p99 inflation), and link-oblivious blocking 100G Eth KV transfers (`81.1% -> 37.1%` SLO collapse).
