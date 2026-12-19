# Ledger: Constant-Time Prefix-Cache & Speculative-Decoding Timing Side-Channel Defense
- **Directory:** `hardware-sidechannel-kv-timing/`
- **Audit Section(s):** Wave 30 — Hardware & Serving Timing Side-Channel Mitigation (KV Prefix Cache + Speculative Decoding)
- **Verification Contract:** `python3 hardware-sidechannel-kv-timing/verify.py` (`PASS`)
- **Last Updated:** Wave 30 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `DeadlinePaced-ReclaimPrefixShield`** | `[PROMISING]` | Cuts KV-hit MI from **2.3219 bits** (`AUC = 1.0000`) to **0.0000 bits** (`AUC = 0.5000`) while reclaiming `13,824 us`/req for **3.0769x** GPU prefill QPS vs F1 at 75% hit rate | Exact non-interference (`MI = 0.0`, `AUC = 0.5`) | Release deadline $D(L)$ depends solely on client-known $L$; freed GPU cycles are work-conservingly reclaimed by concurrent requests |
| **Algo 2: `ObliviousBatch-SpecDecode-Pacer`** | `[PROMISING]` | Cuts spec-decode draft-length MI from **2.1697 bits/step** to **0.0000 bits/step** (`0.00%` underflow over 20k steps at $W=24, \eta=0.15$) while retaining **85.00%** throughput (**2.1985x** vs F1 AR) | Exact at $W \ge 16$ (`0` underflows / 20k steps) | Fixed-shape $(B_{\text{fixed}}, \gamma+1)$ batch eliminates cross-tenant contention; leaky-bucket buffer absorbs draft-length variance |
| **F1: Disable Prefix Cache & SpecDecode** | `[NOT PROMISING]` | Zero leakage, but forfeits **3.0769x** prefill QPS and **2.5865x** decode throughput (naive 1-tok/step worst-case pacing drops decode to **0.80x**) | Exact | Overhead exceeds gain; work-conserving pacing preserves 85%–100% of throughput at identical zero leakage |
| **F2: Global $L_{\max}$ Dummy-Compute Padding** | `[NOT PROMISING]` | On $L=256$ vs $L_{\max}=8192$, inflates GPU prefill compute by **32.00x** (`29.75x` TTFT) and wastes **96.875%** of GPU FLOPs | Exact | Hardware FLOP wall; padding to global $L_{\max}$ wastes $(1 - L/L_{\max})$ of compute when $L$ is already client-known |
| **F3: Uncalibrated Random Jitter Injection** | `[NOT PROMISING]` | Even at $\sigma_{\text{jit}} = 2 \cdot \Delta t$, $N=64$ multi-probe averaging boosts SNR to $16.0$ and collapses attacker ROC-AUC from `0.6358` to **0.9971** | Exact Monte Carlo ($N=64$) | Counterexample: additive zero-mean noise cannot stop repeatable multi-probe averaging ($1/\sqrt{N}$ std decay) |

## Reusable Verified Primitives (For Other Problems)
- **`WorkConservingDeadlinePacer`**: Deterministic client-length-only release schedule $D(L) = t_{\text{base}} + c_{\text{pf}} L$ decoupled from actual GPU completion time so continuous-batching schedulers reclaim 100% of cache-hit cycles with exact zero timing leakage. Lives in `hardware-sidechannel-kv-timing/simulator.py` (`simulate_prefix_cache_defense`) and machine-checked in `proofs.lean` (`deadline_pacing_constant_time_invariance`, `deadline_pacing_feasibility`, `work_conserving_slack_reclamation`).
- **`ObliviousLeakyBucketEgress`**: Fixed-shape verification batching $(B_{\text{fixed}}, \gamma+1)$ paired with a lookahead leaky-bucket token pacer at drain rate $(1-\eta)\mathbb{E}[a+1]$ tokens/step. Lives in `simulator.py` (`simulate_spec_decode_pacer`) and `proofs.lean` (`oblivious_batch_shape_noninterference`, `leaky_bucket_constant_egress_invariance`, `buffer_monotone_safety_margin`).
- **`KBucketTimingPareto`**: Exact $K$-bucket ceiling quantization for deployments permitting bounded $(\varepsilon)$-timing-DP leakage in exchange for reduced hit-TTFT latency. Lives in `simulator.py`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** F1 — Turning off cross-tenant Radix prefix caching and speculative decoding (or naive unbuffered 1-tok/step worst-case pacing) to eliminate timing channels.
  - **`breaks_at`:** Prefix hit rate $h/L \ge 0.25$ and spec-decode acceptance $\alpha \ge 0.60$: forfeits $3.0769\times$ prefill QPS and $2.5865\times$ decode throughput (naive 1-tok/step pacing degrades decode to $0.80\times$, slower than AR).
  - **`salvage`:** Autoregressive baseline and uncached prefill time $D(L)$ remain the exact timing-envelope reference for `DeadlinePaced-ReclaimPrefixShield`.
  - **`closeness`:** Only reasonable when prefix hit rate is near $0\%$ and speculative acceptance $\alpha < 0.2$.
- **`kind`:** `hardware_wall`
  - **`strategy`:** F2 — Padding every request with dummy GPU prefill tokens up to global context limit $L_{\max}=8192$.
  - **`breaks_at`:** Any variable-length workload with $L \le L_{\max}/2$; at $L=256$, inflates GPU prefill compute $32.00\times$ ($29.75\times$ TTFT) and burns $96.875\%$ of GPU FLOPs on dummy compute.
  - **`salvage`:** Padding only to a function of the client's own known length $L$ (not $L_{\max}$) via non-compute release pacing eliminates all FLOP waste.
  - **`closeness`:** Only tolerable if all prompts are fixed-length ($L \approx L_{\max}$).
- **`kind`:** `counterexample`
  - **`strategy`:** F3 — Adding uncalibrated zero-mean Gaussian jitter ($\sigma_{\text{jit}} = 2 \cdot \Delta t$) to raw prefix-hit TTFT without constant-time pacing.
  - **`breaks_at`:** Multi-probe averaging attacks whenever $N \cdot \Delta t^2 > 15 \cdot \sigma_{\text{jit}}^2$; at $N=64$ probes, attacker ROC-AUC surges from `0.6358` ($N=1$) to `0.9971` (total privacy collapse).
  - **`salvage`:** Calibrated noise is only safe when bound to a strict per-tenant query-rate cap + formal $(\varepsilon, \delta)$ privacy budget accountant.
  - **`closeness`:** Only hides timing against single-shot ($N=1$) non-repeatable queries.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `ObliviousBatch-SpecDecode-Pacer` to tree-based speculative verification (Medusa/EAGLE-3) with variable tree depths and dynamic $\alpha$ drift detection.
- [ ] Compose `DeadlinePaced-ReclaimPrefixShield` with disaggregated PD KV transfer over MACsec/TEE fabrics (`scaleout-macsec-tee-ibgda/`) for end-to-end confidential multi-tenant serving.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 30 (Hardware & Serving Timing Side-Channel Defense):** `[Empirical Note — Promising]` `DeadlinePaced-ReclaimPrefixShield` and `ObliviousBatch-SpecDecode-Pacer` eliminate cross-tenant KV-hit (`MI: 2.3219 -> 0.0000 bits`, `AUC: 1.00 -> 0.50`) and speculative-decoding draft-length (`MI: 2.1697 -> 0.0000 bits/step`, `0%` underflow at $W=24$) timing side-channels while preserving `3.0769x` GPU prefill QPS via work-conserving reclamation and `85.00%` of spec-decode throughput (`2.1985x` vs AR), falsifying global $L_{\max}$ dummy padding (`32.0x` FLOP blowup) and uncalibrated jitter (`AUC=0.9971` at $N=64$) (`hardware-sidechannel-kv-timing/`, 12 Lean 4.36.0 theorems).
