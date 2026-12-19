# Ledger: Multi-Tier Priority-Queue Token Pricing & Capacity-Reservation Economics
- **Directory:** `inference-pricing-sla-queue-econ/`
- **Audit Section(s):** Wave 50 — Inference Pricing, SLA Priority Queues & Datacenter Revenue/Watt
- **Verification Contract:** `python3 inference-pricing-sla-queue-econ/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `ValleyFill-Capacity-Reservation-DP` (Algo 2) | `[PROMISING]` | `$4.2876/prov-kW-hr` (`+173.8%` vs F1, `+14.2%` vs F2), `$7.203M` weekly net rev, `100.0%` RT SLO, `95.22%` power util, `1,582.3 B` Batch tok | Exact IC check + 9 Lean 4 theorems + deterministic 168h sim | Optimal when datacenter power capacity (`10 MW`) is the binding constraint; 24h Batch backlog fills every diurnal valley |
| `PowerShadow-VCG-Priority-Pricing` (Algo 1) | `[PROMISING]` | `$4.0776/prov-kW-hr` (`+160.4%` vs F1), `$4.5342/cons-kW-hr` (highest consumed-energy yield), `100.0%` RT SLO, `89.93%` power util | Exact single-crossing IC/IR + deterministic sim | Strict preemptive priority eliminates HoL blocking and captures high-WTP RT surplus; without 24h Batch buffering leaves 5.3 pp power headroom unfilled |
| `Static-Partition-NoPreempt` (F2) | `[NOT PROMISING]` | `$3.7538/prov-kW-hr` (`-$896.7K/wk` vs Algo 2), `93.18%` RT SLO (drops peak RT), `86.89%` power util | Exact partition model + Lean 4 Thm 5 | Hard 50/25/25 partition cannot borrow Batch GPUs during RT peaks or borrow idle RT GPUs during off-peak valleys |
| `Flat-FIFO-SingleTier-Pricing` (F1) | `[NOT PROMISING]` | `$1.5661/prov-kW-hr` (`$2.631M` net rev), `91.97%` RT SLO, `0.0 B` Batch served, `71.11%` power util | Exact FIFO HoL model + Lean 4 Thm 4, 8 | Single `$1.85` flat price prices out Batch (`$0.95` WTP), forfeits RT surplus (`$4.50` WTP), and triggers HoL SLO penalties above 65% util |

## Reusable Verified Primitives (For Other Problems)
- **`SingleCrossingPriorityMenu`**: Setting tier price spreads inside $[\alpha_{\text{low}}\Delta W, \alpha_{\text{high}}\Delta W]$ under preemptive priority queueing guarantees truthful self-selection (IC/IR) across Realtime, Flex, and Batch tiers (`inference-pricing-sla-queue-econ/simulator.py`, `proofs.lean` Theorems 1–3, 9).
- **`DiurnalBatchValleyFiller`**: Buffering 24h-SLA Batch tokens to fill idle power valleys up to `95%+` of the fixed facility power envelope lifts datacenter Revenue per Provisioned Watt by `+14.2%` over static partitions with `0%` RT SLO loss (`inference-pricing-sla-queue-econ/simulator.py`, `proofs.lean` Theorems 5–7).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** `Flat-FIFO-SingleTier-Pricing` — charge one uniform token price (`$1.85/1M tok`) and serve all incoming requests in a single FIFO queue.
  - **`breaks_at`:** Fails simultaneously on two fronts: (1) FIFO HoL blocking degrades RT SLO to `91.97%` whenever aggregate utilization exceeds `65%` ($T_{\text{batch}} + T_{\text{RT}} > D_{\text{SLO}}$), triggering heavy SLA penalties; (2) uniform pricing above `$0.95/1M tok` prices out `100%` of elastic Batch volume while under-pricing `$4.50` Realtime demand, cutting yield to `$1.5661/prov-kW-hr`.
  - **`salvage`:** Single-tier pricing is only clean for a homogeneous workload where all users share identical latency sensitivity $\alpha$ and willingness-to-pay.
  - **`closeness`:** Only viable if cluster utilization is capped `< 55%` and no Batch tier exists (still forfeiting `> 40%` of potential datacenter Revenue/Watt).
- **`kind`:** `known_barrier`
  - **`strategy`:** `Static-Partition-NoPreempt` — statically dedicate `50%` GPUs to RT, `25%` to Flex, and `25%` to Batch with no cross-tier preemption or borrowing.
  - **`breaks_at`:** Under `3.5:1` diurnal RT swings and `37.5%` GPU idle power floor, the `50%` RT slice overflows during peak hours (`93.18%` RT SLO) while sitting mostly idle overnight, forfeiting `$896.7K/week` (`14.2%` Revenue/Watt) vs work-conserving `ValleyFill-Capacity-Reservation-DP`.
  - **`salvage`:** Isolation guarantees from static partitioning can be replicated *without* capacity waste using strict preemptive priority queueing + dynamic Erlang-C headroom reservation (`4–6%` margin).
  - **`closeness`:** Competitive only under flat 24/7 traffic (peak-to-trough `< 1.2`) where partition utilization stays uniformly above `90%`.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend the pricing menu to couple real-time wholesale electricity prices (`$/MWh`) with DVFS frequency scaling during grid peak-shaving events.
- [ ] Model KV-cache preemption/recomputation cost when Realtime traffic preempts long-context Flex requests mid-decode.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 50 (Inference Pricing & Queue Economics):** `[Empirical Note — Promising]` IC/IR 3-tier priority pricing paired with 24h Batch valley-filling (`ValleyFill-Capacity-Reservation-DP`) reaches `$4.2876/prov-kW-hr` (`+173.8%` vs flat FIFO, `+14.2%` vs static partition) at `100.0%` RT SLO and `95.22%` power utilization.
- **Wave 50 (Inference Pricing & Queue Economics):** `[Empirical Note — Not Promising / Falsified]` Flat FIFO pricing (`91.97%` RT SLO, `$1.5661/prov-kW-hr`) and non-preemptive static GPU partitioning (`93.18%` RT SLO, `-$896.7K/wk`) are formally falsified under diurnal multi-tier serving.
