# Idempotency-Gated Speculative Agent Tool Execution (`SpecTool-IdempGate`)

Speculative parallel execution of predicted read-only/idempotent tool calls overlapped with LLM reasoning, strictly gating side-effecting writes and bounding wasted API cost via the exact break-even confidence threshold $p^*$, backed by 9 machine-checked pure Lean 4 theorems.

## Technical Overview

In multi-step tool-calling agent workflows, sequential execution pays $t_{\text{LLM}} + t_{\text{tool}}$ at every step. Speculating the predicted tool call in parallel with LLM reasoning reduces hit latency to $\max(t_{\text{LLM}}, t_{\text{tool}})$—saving exactly $\min(t_{\text{LLM}}, t_{\text{tool}})$ on the critical path—but introduces two hazards if done naively:
1. **Side-effect violations:** Mispredicting a non-idempotent write (`send_email`, `issue_refund`, `deploy`) triggers irreversible external effects or expensive rollback penalties.
2. **Wasted API cost bloat:** Speculating expensive, low-confidence read-only tools (`p < p*`) wastes API budget faster than latency savings recover it.

`SpecTool-IdempGate` enforces a two-condition gate on every step:
$$\text{speculate}(s) \iff \text{isReadOnly}(s) \;\land\; p_s \ge p_s^* = \frac{c_{\text{tool}}}{v_{\text{lat}} \cdot \min(t_{\text{LLM}}, t_{\text{tool}}) + c_{\text{tool}}}$$
guaranteeing **0 side-effect violations**, **0 rollback cost**, **non-negative expected net economic gain**, and `1.22x–1.27x` end-to-end speedup across multi-step agent DAGs.

## Lean 4 Theorem Inventory (`proofs.lean`)

Verified with pure Lean 4 `Init` only (0 external libraries, 0 `sorry`, 0 custom axioms):

1. `idemp_gate_zero_side_effect_violation_step` — Single-step idempotency gate implies zero side-effect violations and zero rollback cost.
2. `idemp_gate_zero_violations_dag` — Multi-step DAG invariant: if all steps obey the idempotency gate, `totalViolations = 0` and `totalRollbackCost = 0`.
3. `unguarded_write_miss_triggers_violation` — Any mispredicted speculated write strictly triggers `≥ 1` violation and `≥ cRollback` rollback cost.
4. `spec_hit_latency_reduction_exact` — Exact per-step overlap identity: `specHitLatency + min(tLLM, tTool) = seqLatency`.
5. `spec_hit_latency_bounds` — Strict critical-path latency reduction (`specHitLatency < seqLatency`) whenever `tLLM > 0` and `tTool > 0`.
6. `dag_critical_path_latency_reduction_bound` — Multi-step DAG latency conservation (`dagSpecLatency + dagSavedLatency = dagSeqLatency`) and upper bound.
7. `breakeven_confidence_threshold_iff` — Exact algebraic characterization of $p^*$: `(P - p) * C_miss < p * V_lat ↔ P * C_miss < p * (V_lat + C_miss)`.
8. `wasted_api_cost_upper_bound` — Wasted API cost across any workflow is strictly bounded by `missedSpecCount * C_max ≤ specCount * C_max`.
9. `gated_dag_nonnegative_expected_gain` — Gating every speculated step at `p ≥ p*` guarantees cumulative expected latency gain `≥` cumulative expected wasted API cost across the entire DAG.

## Verified Benchmark Metrics (`sim.py`, `500` traces per workflow, `seed=42`)

| Workflow | Policy | Mean Latency (Speedup) | Wasted API | Rollback Cost | Write Violations | Net Cost |
|---|---|---:|---:|---:|---:|---:|
| **Research-QA** | Sequential Execution | 5900.0 ms (1.00x) | 0.00c | 0.00c | 0.0% (0) | 30.75c |
| *(8-step)* | **SpecTool-IdempGate** | **4633.3 ms (1.27x, -21.5%)** | **0.15c** | **0.00c** | **0.0% (0)** | **25.83c** |
| | Always-Spec Read-Only | 4378.4 ms (1.35x, -25.8%) | 4.26c | 0.00c | 0.0% (0) | 28.92c |
| | Unguarded Speculation | 4689.8 ms (1.26x, -20.5%) | 0.22c | 12.88c | 36.8% (184) | 39.01c |
| **Enterprise-Ops** | Sequential Execution | 7430.0 ms (1.00x) | 0.00c | 0.00c | 0.0% (0) | 35.69c |
| *(10-step)* | **SpecTool-IdempGate** | **6081.2 ms (1.22x, -18.2%)** | **0.16c** | **0.00c** | **0.0% (0)** | **30.46c** |
| | Always-Spec Read-Only | 5922.8 ms (1.25x, -20.3%) | 3.08c | 0.00c | 0.0% (0) | 32.74c |
| | Unguarded Speculation | 6228.2 ms (1.19x, -16.2%) | 0.32c | 101.76c | 72.6% (556) | 132.96c |
| **Code-CI-Agent** | Sequential Execution | 8510.0 ms (1.00x) | 0.00c | 0.00c | 0.0% (0) | 43.92c |
| *(12-step)* | **SpecTool-IdempGate** | **6959.2 ms (1.22x, -18.2%)** | **0.04c** | **0.00c** | **0.0% (0)** | **37.75c** |
| | Always-Spec Read-Only | 6744.4 ms (1.26x, -20.7%) | 6.92c | 0.00c | 0.0% (0) | 43.77c |
| | Unguarded Speculation | 7533.2 ms (1.13x, -11.5%) | 0.22c | 139.40c | 66.2% (464) | 179.63c |

## Reproduction Commands

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
