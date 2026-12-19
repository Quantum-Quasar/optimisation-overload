# Ledger: Dynamic Prefill-to-Decode GPU Pool Ratio Autoscaler
- **Directory:** `prefill-decode-autoscaler-queue/`
- **Audit Section(s):** `Sec 4.5`
- **Verification Contract:** `python3 prefill-decode-autoscaler-queue/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `MGc-CUSUM-Hysteresis-Autoscaler` | `[PROMISING]` | `63.79 req/s` goodput (`97.0%` SLO, `1.66x` > Static), `516.9 ms` p95 TTFT, `29.4 ms` p95 ITL, `55` migrations (`8.82x` < Reactive) | Yes (exact GPU conservation + M/G/c model) | CUSUM shift detector + M/G/c SLO optimizer + drain-cost hysteresis gate eliminates thrashing while tracking diurnal shifts |
| `Predictive-Fluid-Proactive-Scaler` | `[PROMISING]` | `62.43 req/s` goodput (`95.0%` SLO, `1.63x` > Static), `533.4 ms` p95 TTFT, `33.1 ms` p95 ITL, `63` migrations | Yes (exact GPU conservation) | Trend-extrapolated fluid balance with variance headroom and warm KV-drain handoff |
| `Static-50-50-Split` | `[NOT PROMISING]` | `38.35 req/s` goodput (`58.3%` SLO), `9,731.3 ms` p95 TTFT, `107.6 ms` p95 ITL | Yes | Fixed $N_P=16, N_D=16$ starves decode in morning chat and prefill in afternoon 15.5K long-context |
| `Reactive-QueueDepth-NoHysteresis` | `[NOT PROMISING]` | `59.67 req/s` goodput (`90.8%` SLO), `62.3 ms` p95 ITL (>50 ms SLO), `485` migrations (`5,820 GPU-s` downtime) | Yes | Unguarded utilization switching oscillates on stochastic arrival jitter and wastes GPUs in 12s drain windows |
| `Colocated-Uniform-NoDisagg` | `[NOT PROMISING]` | `42.16 req/s` goodput (`64.1%` SLO), `113.2 ms` p95 ITL (`2.26x` > SLO) | Yes | Long 15.5K prefills stall colocated decode steps |

## Reusable Verified Primitives (For Other Problems)
- **M/G/c CUSUM Hysteresis Gate (`MGc-CUSUM-Hysteresis-Autoscaler`, Lean: `hysteresis_net_gain_positive`, `dwell_bounds_switches`)**: Triggers pool migration only when projected SLO goodput gain exceeds drain-induced offline capacity loss $\Delta \cdot T_{\text{drain}} / (N \cdot T_{\text{int}})$.
- **Exact Pool-Conservation Migration Operator (`gpu_pool_conservation`, `migrate_d_to_p_conserves`)**: Guarantees $N_P + N_D = N$ and $1 \le N_P \le N - 1$ across arbitrary diurnal workload shifts.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** `Static-50-50-Split` — Fixed equal partition ($N_P = N_D = 16$) across all hours.
  - **`breaks_at`:** Diurnal prompt-length shifts where $\lambda \mathbb{E}[S_P] > N/2$ (e.g., $L_p = 15.5\text{K}, \lambda = 36\text{ rps} \Rightarrow \rho_P > 1.1$, causing `9,731.3 ms` p95 TTFT) or decode-heavy morning chat (`107.6 ms` p95 ITL).
  - **`salvage`:** Zero migration downtime (`0 GPU-s`) and trivial routing when traffic mix is stationary.
  - **`closeness`:** Viable only when the ratio of prefill-to-decode compute demand stays within $0.8\text{--}1.2\times$ of $1:1$.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `Reactive-QueueDepth-NoHysteresis` — Migrating GPUs whenever instantaneous $\rho_P / \rho_D$ differs by $>3\%$ without dwell-time or drain-cost gating.
  - **`breaks_at`:** Stochastic $\pm 5\%$ arrival/length jitter with $T_{\text{drain}} = 12\text{ s}$: triggers `485` migrations (`5,820 GPU-s` lost capacity) and pushes p95 ITL to `62.3 ms` (> 50 ms SLO).
  - **`salvage`:** Fast reaction to step changes once wrapped with a CUSUM drift detector and gain-vs-drain hysteresis gate.
  - **`closeness`:** Becomes viable only if KV-drain + role-switch latency drops below `< 1 s` (e.g., dual-resident weights with instant RDMA KV handoff).
- **`kind`:** `known_barrier`
  - **`strategy`:** `Colocated-Uniform-NoDisagg` — Running prefill and decode on every GPU without disaggregation.
  - **`breaks_at`:** Prompts $L_p \ge 8\text{K}$ under interactive `50 ms` ITL SLO (`113.2 ms` p95 ITL, `64.1%` SLO attainment).
  - **`salvage`:** Eliminates cross-node KV transfer overhead for short prompts ($L_p \le 512$).
  - **`closeness`:** Requires aggressive sub-512-token chunked prefill to approach disaggregated ITL isolation.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend to heterogeneous GPU fleets (e.g., B200 prefill pool + H100/FP8 decode pool) with asymmetric $R_P, R_D$.
- [ ] Couple P/D autoscaling with KV-cache compression (`kv-cache-compression-svd-lowrank/`) to raise decode concurrency $C_D$ per D-GPU.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.5:** `[Empirical Note — Promising]` M/G/c CUSUM hysteresis autoscaling (`prefill-decode-autoscaler-queue/`) delivers `63.79 req/s` SLO-compliant goodput (`97.0%` SLO, `1.66x` over static 50/50 split) with `8.82x` fewer migrations than unguarded reactive scaling.
- **Section 4.5:** `[Empirical Note — Not Promising / Falsified]` Static 50/50 P/D splits (`58.3%` SLO, `9,731 ms` p95 TTFT), colocated non-disaggregated serving (`113.2 ms` p95 ITL), and unguarded reactive queue-depth scaling (`485` thrashing migrations) are falsified under diurnal prompt shifts.
