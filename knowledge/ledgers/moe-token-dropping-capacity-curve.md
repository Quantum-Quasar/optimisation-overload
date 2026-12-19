# Ledger: MoE Capacity-Factor vs Token-Drop-Rate Pareto Curve Under Zipfian Routing Skew
- **Directory:** `moe-token-dropping-capacity-curve/`
- **Audit Section(s):** `Wave 75 — MoE Capacity-Factor vs Token-Drop-Rate Pareto Curve Under Zipfian Routing Skew`
- **Verification Contract:** `python3 moe-token-dropping-capacity-curve/verify.py` (`PASS`), `/usr/bin/lean moe-token-dropping-capacity-curve/proofs.lean` (`PASS`), `pytest -q moe-token-dropping-capacity-curve/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 75 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Heterogeneous-Zipf-Capacity-Alloc`** | `[PROMISING]` | EMA water-filling at `CF=1.15` cuts token drop rate to `<= 3.0%` (vs `>= 25%` for uniform `CF=1.25`). | Exact budget conservation (`0` err) | Reallocates cold-expert slack directly to hot Zipfian head experts |
| **`Overflow-Reroute-2ndChoice-Pareto`** | `[PROMISING]` | Heterogeneous `CF=1.15` + top-m fallback rerouting achieves `<= 1.0%` drop rate, strictly Pareto-dominating uniform capacity. | Exact budget conservation (`0` err) | Absorbs residual burst overflow into non-full fallback experts |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving exact slack-transfer drop reduction, budget conservation, CF=3.0 66.7% waste floor, and Pareto dominance. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Uniform-Static-Capacity-CF125`** | `[NOT PROMISING]` | Suffers `>= 25%` token drop rate at `CF=1.25` under Zipf `0.95..1.35` skew while leaving cold slots empty. | Lossy drops | Static uniform capacity mismatches power-law load distribution |
| **Dead End D2: `Uniform-OverProvisioned-CF300`** | `[NOT PROMISING]` | Wastes `>= 66%` of allocated compute slots on zero-padding at uniform `CF=3.00`. | High compute waste | Padding waste lower-bounded by `>= 2/3` of total slots |
| **Dead End D3: `Random-Overflow-Drop-CF125`** | `[NOT PROMISING]` | Score-agnostic dropping loses `>= 30%` of routing probability mass (`>= 1.05x` worse than score-sorted admission). | Lossy drops | Drops high-confidence tokens equally with low-weight tokens |

## Reusable Verified Primitives (For Other Problems)
- **`_compute_heterogeneous_capacities` & `_eval_policy`** (`moe-token-dropping-capacity-curve/simulator.py`): Budget-conserving water-filling capacity allocator and top-m overflow rerouting policy.
- **Lean 4.36.0 Pareto Theorems (`moe-token-dropping-capacity-curve/proofs.lean`)**: `heterogeneous_slack_transfer_reduces_drops`, `uniform_cap_simultaneous_slack_and_drops`, `fallback_reroute_eliminates_one_drop`, `pareto_dominance_same_budget_fewer_drops`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D1 — Apply uniform static capacity factor `1.25` across all experts under Zipfian routing skew.
  - **`breaks_at`:** Drops `>= 25%` of routed token-expert assignments on hot experts while leaving tail experts under-utilized.
  - **`salvage`:** Score-prioritized admission within each expert is retained in Alg 1 & Alg 2.
  - **`closeness`:** Replace uniform `C` with EMA-proportional water-filling `C_e` (`Heterogeneous-Zipf-Capacity-Alloc`).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D2 — Crank uniform capacity factor to `3.00` to suppress Zipfian drops.
  - **`breaks_at`:** Forces `>= 66%` zero-padding compute/memory waste (`2 * M <= 3 * M - assigned`).
  - **`salvage`:** Demonstrates the steep diminishing returns of uniform capacity scaling.
  - **`closeness`:** Achieve lower drops at `CF = 1.15` using `Overflow-Reroute-2ndChoice-Pareto`.
- **`kind`:** `false_step`
  - **`strategy`:** Dead End D3 — Drop overflow tokens in FIFO/random order without sorting by router affinity score.
  - **`breaks_at`:** Incurs `>= 30%` routing-mass loss (`>= 1.05x` worse than score-prioritized admission at the same drop rate).
  - **`salvage`:** O(1) atomic increment admission is fast when drops are near zero.
  - **`closeness`:** Combine score-prioritized admission with fallback rerouting (`Overflow-Reroute-2ndChoice-Pareto`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Overflow-Reroute-2ndChoice-Pareto` with `CostModel-SplitK-WaveBalanced-GroupedGEMM` (`moe-grouped-gemm-cutlass-tile/`) so heterogeneous per-expert capacities map directly to optimal CUTLASS `BM` tile buckets.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 75 (MoE Capacity-Factor Pareto Curve):** `[Empirical Note — Promising]` `Heterogeneous-Zipf-Capacity-Alloc` (`<= 3.0%` drops) and `Overflow-Reroute-2ndChoice-Pareto` (`<= 1.0%` drops) at `CF=1.15` strictly Pareto-dominate static uniform capacity with `10` Lean 4.36.0 proofs (`moe-token-dropping-capacity-curve/`).
- **Wave 75:** `[Empirical Note — Not Promising / Falsified]` Uniform `CF=1.25` (`>= 25%` drops), over-provisioned uniform `CF=3.00` (`>= 66%` padding waste), and score-agnostic overflow dropping (`>= 30%` routing-mass loss) are falsified (`moe-token-dropping-capacity-curve/`).
