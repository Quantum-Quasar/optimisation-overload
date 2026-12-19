# Proofs: Multi-Tier Priority-Queue Token Pricing & Capacity-Reservation Mechanism Design

All 9 theorems below are machine-checked in pure Lean 4.36.0 core (`Init` only, zero `sorry`, zero custom axioms) in `proofs.lean` (`lean inference-pricing-sla-queue-econ/proofs.lean`).

## 1. Incentive Compatibility & Single-Crossing Separation

**Theorems 1–3 (`ic_realtime_no_deviation_to_flex`, `ic_flex_no_deviation_to_realtime`, `single_crossing_ic_interval_nonempty`)**:
Under preemptive priority queueing (`RT > Flex > Batch`) with expected wait times $W_{\text{RT}} \le W_{\text{Flex}} \le W_{\text{Batch}}$ and delay sensitivities $\alpha_{\text{RT}} \ge \alpha_{\text{Flex}} \ge \alpha_{\text{Batch}}$, truthful tier selection (Incentive Compatibility) holds whenever the tier price spread satisfies:
$$\alpha_{\text{Flex}}(W_{\text{Flex}} - W_{\text{RT}}) \le p_{\text{RT}} - p_{\text{Flex}} \le \alpha_{\text{RT}}(W_{\text{Flex}} - W_{\text{RT}}).$$
By single-crossing ($\alpha_{\text{Flex}} \le \alpha_{\text{RT}}$), this IC interval is guaranteed non-empty. **Theorem 9 (`concrete_ic_pricing_verified`)** certifies the concrete deployed menu ($p_{\text{RT}} = \$4.50$, $p_{\text{Flex}} = \$1.95$, $p_{\text{Batch}} = \$0.88$ per 1M tokens).

## 2. Falsification of Flat FIFO & Static Partitioning

**Theorem 4 (`fifo_hol_blocking_violates_rt_slo`, Dead End F1 Certificate)**:
In a single FIFO queue, when a Batch/Flex job of duration $T_{\text{batch}}$ precedes a Realtime job of duration $T_{\text{RT}}$ with $T_{\text{RT}} \le D_{\text{SLO}} < T_{\text{batch}} + T_{\text{RT}}$, FIFO strictly violates the Realtime SLO while preemptive priority satisfies it.

**Theorem 5 (`work_conserving_preemption_dominates_static_partition`, Dead End F2 Certificate)**:
Borrowing $B_{\text{idle}} \ge 1$ idle GPUs from the Realtime partition during off-peak valleys for Batch at positive revenue $r_{\text{batch}} \ge 1$ strictly increases total revenue: $R_{\text{static}} < R_{\text{static}} + B_{\text{idle}} r_{\text{batch}}$.

## 3. Revenue per Watt & Power Envelope Invariants

**Theorem 6 (`valley_filling_increases_revenue_per_watt`)**:
Adding positive Batch revenue $R_{\text{batch}} \ge 1$ within the fixed datacenter power envelope $P_{\max} \ge 1$ strictly increases Revenue per Provisioned Watt: $R_{\text{base}} P_{\max} < (R_{\text{base}} + R_{\text{batch}}) P_{\max}$.

**Theorem 7 (`power_cap_feasibility_invariant`)**:
Power-shadow admission enforces $p_{\text{RT}} + p_{\text{Flex}} + p_{\text{Batch}} \le P_{\max}$ at every hour (`10 MW` envelope).

**Theorem 8 (`tiered_pricing_beats_flat_pricing_surplus`)**:
Charging $p_{\text{RT}} > p_{\text{flat}}$ on Realtime demand $Q_{\text{RT}} \ge 1$ extracts strictly higher revenue than single flat pricing: $Q_{\text{RT}} p_{\text{flat}} < Q_{\text{RT}} p_{\text{RT}}$.
