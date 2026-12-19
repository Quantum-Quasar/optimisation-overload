/-
  Formal Proofs for Idempotency-Gated Speculative Agent Tool Execution
  (`SpecTool-IdempGate`).

  Pure Lean 4 Init only (no external libraries, no admitted goals, no custom assumptions).
  Formalizes:
    1. Step-level zero side-effect violation and zero rollback cost under idempotency gate
    2. Multi-step DAG zero side-effect violations and zero rollback cost invariant
    3. Unguarded write misprediction strictly triggers side-effect violation and rollback cost
    4. Exact per-step critical-path latency reduction on speculative hit: min(tLLM, tTool)
    5. Strict latency reduction bound for positive LLM & tool latencies
    6. Multi-step DAG critical-path latency conservation and upper bound
    7. Exact break-even confidence threshold p* = C_miss / (V_lat + C_miss)
    8. Wasted API cost upper bound across multi-step workflows
    9. Confidence-gated DAG non-negative cumulative expected net gain
-/

namespace SpecToolIdempGate

/-- Representation of one step in an agent tool-calling workflow DAG. -/
structure AgentStep where
  isReadOnly : Bool
  speculated : Bool
  hit : Bool
  tLLM : Nat
  tTool : Nat
  cTool : Nat
  cRollback : Nat
  confNum : Nat      -- confidence numerator p in [0, P]
  valLat : Nat       -- value of latency saved on hit (v_lat)

/-- Sequential execution latency for one step: LLM reasoning + tool execution. -/
def seqLatency (tLLM tTool : Nat) : Nat := tLLM + tTool

/-- Speculative hit latency: LLM reasoning and predicted tool overlap in parallel. -/
def specHitLatency (tLLM tTool : Nat) : Nat := Nat.max tLLM tTool

/-- Actual step latency under speculative execution (zero extra latency on read-only miss;
    sequential fallback runs the true tool after LLM finishes). -/
def stepLatency (s : AgentStep) : Nat :=
  if s.speculated && s.hit then specHitLatency s.tLLM s.tTool
  else seqLatency s.tLLM s.tTool

/-- Latency saved on a single step relative to sequential execution. -/
def stepSavedLatency (s : AgentStep) : Nat :=
  if s.speculated && s.hit then Nat.min s.tLLM s.tTool else 0

/-- Side-effect violation indicator: 1 iff a non-idempotent write is speculated and mispredicted. -/
def stepViolation (s : AgentStep) : Nat :=
  if (!s.isReadOnly) && s.speculated && (!s.hit) then 1 else 0

/-- Rollback/compensation cost incurred on a mispredicted side-effecting write. -/
def stepRollbackCost (s : AgentStep) : Nat :=
  if (!s.isReadOnly) && s.speculated && (!s.hit) then s.cRollback else 0

/-- Wasted API call cost incurred when a speculated tool call misses. -/
def stepWastedApiCost (s : AgentStep) : Nat :=
  if s.speculated && (!s.hit) then s.cTool else 0

/-- Idempotency gate predicate: speculation is permitted only for read-only/idempotent tools. -/
def obeysIdempGate (s : AgentStep) : Prop :=
  s.speculated = true → s.isReadOnly = true

/-- DAG-level aggregations over a list of sequential critical-path steps. -/
def totalViolations : List AgentStep → Nat
  | [] => 0
  | s :: rest => stepViolation s + totalViolations rest

def totalRollbackCost : List AgentStep → Nat
  | [] => 0
  | s :: rest => stepRollbackCost s + totalRollbackCost rest

def dagSeqLatency : List AgentStep → Nat
  | [] => 0
  | s :: rest => seqLatency s.tLLM s.tTool + dagSeqLatency rest

def dagSpecLatency : List AgentStep → Nat
  | [] => 0
  | s :: rest => stepLatency s + dagSpecLatency rest

def dagSavedLatency : List AgentStep → Nat
  | [] => 0
  | s :: rest => stepSavedLatency s + dagSavedLatency rest

def totalWastedApiCost : List AgentStep → Nat
  | [] => 0
  | s :: rest => stepWastedApiCost s + totalWastedApiCost rest

def missedSpecCount : List AgentStep → Nat
  | [] => 0
  | s :: rest => (if s.speculated && (!s.hit) then 1 else 0) + missedSpecCount rest

def specCount : List AgentStep → Nat
  | [] => 0
  | s :: rest => (if s.speculated then 1 else 0) + specCount rest

/-- Scaled expected latency-savings gain across speculated steps in a DAG. -/
def dagExpectedGain : List AgentStep → Nat
  | [] => 0
  | s :: rest => (if s.speculated then s.confNum * s.valLat else 0) + dagExpectedGain rest

/-- Scaled expected wasted API cost across speculated steps in a DAG (scale P). -/
def dagExpectedWaste (P : Nat) : List AgentStep → Nat
  | [] => 0
  | s :: rest => (if s.speculated then (P - s.confNum) * s.cTool else 0) + dagExpectedWaste P rest

/-- Theorem 1: Under the idempotency gate, a single step incurs zero side-effect violations
    and zero rollback cost. -/
theorem idemp_gate_zero_side_effect_violation_step (s : AgentStep) (hgate : obeysIdempGate s) :
    stepViolation s = 0 ∧ stepRollbackCost s = 0 := by
  unfold obeysIdempGate at hgate
  unfold stepViolation stepRollbackCost
  cases hspec : s.speculated with
  | false => simp
  | true =>
    have hro : s.isReadOnly = true := hgate hspec
    simp [hro]

/-- Theorem 2: Multi-step DAG zero side-effect violation invariant.
    If every step in a workflow obeys the idempotency gate, total side-effect violations
    and total rollback cost across the entire DAG are identically zero. -/
theorem idemp_gate_zero_violations_dag
    (steps : List AgentStep) (hall : ∀ s ∈ steps, obeysIdempGate s) :
    totalViolations steps = 0 ∧ totalRollbackCost steps = 0 := by
  induction steps with
  | nil => simp [totalViolations, totalRollbackCost]
  | cons s rest ih =>
    have hs := idemp_gate_zero_side_effect_violation_step s (hall s (List.mem_cons_self ..))
    have hrest := ih (fun x hx => hall x (List.mem_cons_of_mem s hx))
    simp only [totalViolations, totalRollbackCost]
    omega

/-- Helper: `totalViolations` and `totalRollbackCost` decompose additively over append. -/
private theorem violations_append (xs ys : List AgentStep) :
    totalViolations (xs ++ ys) = totalViolations xs + totalViolations ys := by
  induction xs with
  | nil => simp [totalViolations]
  | cons s rest ih => simp only [List.cons_append, totalViolations, ih, Nat.add_assoc]

private theorem rollback_append (xs ys : List AgentStep) :
    totalRollbackCost (xs ++ ys) = totalRollbackCost xs + totalRollbackCost ys := by
  induction xs with
  | nil => simp [totalRollbackCost]
  | cons s rest ih => simp only [List.cons_append, totalRollbackCost, ih, Nat.add_assoc]

/-- Theorem 3: Unguarded speculation on a non-idempotent write that misses strictly
    triggers a side-effect violation (`≥ 1`) and incurs at least `s.cRollback` rollback cost. -/
theorem unguarded_write_miss_triggers_violation
    (s : AgentStep) (pre post : List AgentStep)
    (hwrite : s.isReadOnly = false) (hspec : s.speculated = true) (hmiss : s.hit = false) :
    1 ≤ totalViolations (pre ++ s :: post) ∧
    s.cRollback ≤ totalRollbackCost (pre ++ s :: post) := by
  rw [violations_append, rollback_append]
  simp [totalViolations, totalRollbackCost, stepViolation, stepRollbackCost,
        hwrite, hspec, hmiss]
  omega

/-- Theorem 4: Exact per-step critical-path latency reduction on a speculative hit.
    Overlapping tool execution with LLM reasoning saves exactly `min(tLLM, tTool)`. -/
theorem spec_hit_latency_reduction_exact (tLLM tTool : Nat) :
    specHitLatency tLLM tTool + Nat.min tLLM tTool = seqLatency tLLM tTool := by
  unfold specHitLatency seqLatency
  simp only [Nat.max_def, Nat.min_def]
  split <;> omega

/-- Theorem 5: Strict per-step latency reduction when both LLM and tool latencies are positive. -/
theorem spec_hit_latency_bounds (tLLM tTool : Nat) (hL : 0 < tLLM) (hT : 0 < tTool) :
    specHitLatency tLLM tTool < seqLatency tLLM tTool ∧
    1 ≤ Nat.min tLLM tTool := by
  unfold specHitLatency seqLatency
  simp only [Nat.max_def, Nat.min_def]
  split <;> omega

/-- Theorem 6: Multi-step DAG critical-path latency conservation and reduction bound.
    Total speculative DAG latency plus total saved overlap equals sequential latency,
    so `dagSpecLatency ≤ dagSeqLatency`. -/
theorem dag_critical_path_latency_reduction_bound (steps : List AgentStep) :
    dagSpecLatency steps + dagSavedLatency steps = dagSeqLatency steps ∧
    dagSpecLatency steps ≤ dagSeqLatency steps := by
  induction steps with
  | nil => simp [dagSpecLatency, dagSavedLatency, dagSeqLatency]
  | cons s rest ih =>
    simp only [dagSpecLatency, dagSavedLatency, dagSeqLatency, stepLatency, stepSavedLatency]
    cases h : (s.speculated && s.hit) with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      omega
    | true =>
      simp only [↓reduceIte]
      have hstep := spec_hit_latency_reduction_exact s.tLLM s.tTool
      omega

/-- Theorem 7: Exact break-even confidence threshold `p* = C_miss / (V_lat + C_miss)`.
    For integer-scaled probability `p ≤ P`, expected latency savings strictly exceed
    expected wasted API cost iff `P * C_miss < p * (V_lat + C_miss)`. -/
theorem breakeven_confidence_threshold_iff (p P V_lat C_miss : Nat) (hp : p ≤ P) :
    (P - p) * C_miss < p * V_lat ↔ P * C_miss < p * (V_lat + C_miss) := by
  have hsub : (P - p) * C_miss + p * C_miss = P * C_miss := by
    rw [← Nat.add_mul, Nat.sub_add_cancel hp]
  have hdist : p * (V_lat + C_miss) = p * V_lat + p * C_miss := Nat.mul_add p V_lat C_miss
  omega

/-- Theorem 8: Wasted API cost upper bound across multi-step workflows.
    If every speculated call has API cost `≤ C_max`, total wasted cost on misses is bounded
    by `missedSpecCount * C_max`, which is bounded by `specCount * C_max`. -/
theorem wasted_api_cost_upper_bound
    (steps : List AgentStep) (C_max : Nat)
    (hbound : ∀ s ∈ steps, s.speculated = true → s.cTool ≤ C_max) :
    totalWastedApiCost steps ≤ missedSpecCount steps * C_max ∧
    missedSpecCount steps ≤ specCount steps := by
  induction steps with
  | nil => simp [totalWastedApiCost, missedSpecCount, specCount]
  | cons s rest ih =>
    have hrest := ih (fun x hx => hbound x (List.mem_cons_of_mem s hx))
    simp only [totalWastedApiCost, missedSpecCount, specCount, stepWastedApiCost]
    cases hspec : s.speculated with
    | false =>
      simp only [Bool.false_and, Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
      omega
    | true =>
      have hc : s.cTool ≤ C_max := hbound s (List.mem_cons_self ..) hspec
      cases hhit : s.hit with
      | true =>
        simp only [Bool.true_and, Bool.not_true, Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
        omega
      | false =>
        simp only [Bool.true_and, Bool.not_false, ↓reduceIte]
        have hmul : (1 + missedSpecCount rest) * C_max = C_max + missedSpecCount rest * C_max := by
          rw [Nat.add_mul, Nat.one_mul]
        omega

/-- Theorem 9: Confidence-gated DAG non-negative expected net gain.
    If every speculated step satisfies `confNum ≤ P` and the break-even gate
    `P * cTool ≤ confNum * (valLat + cTool)`, then cumulative expected latency-savings gain
    across the DAG is at least cumulative expected wasted API cost. -/
theorem gated_dag_nonnegative_expected_gain
    (P : Nat) (steps : List AgentStep)
    (hprob : ∀ s ∈ steps, s.confNum ≤ P)
    (hgate : ∀ s ∈ steps, s.speculated = true → P * s.cTool ≤ s.confNum * (s.valLat + s.cTool)) :
    dagExpectedWaste P steps ≤ dagExpectedGain steps := by
  induction steps with
  | nil => simp [dagExpectedWaste, dagExpectedGain]
  | cons s rest ih =>
    have hrest := ih
      (fun x hx => hprob x (List.mem_cons_of_mem s hx))
      (fun x hx => hgate x (List.mem_cons_of_mem s hx))
    simp only [dagExpectedWaste, dagExpectedGain]
    cases hspec : s.speculated with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
      exact hrest
    | true =>
      simp only [↓reduceIte]
      have hp : s.confNum ≤ P := hprob s (List.mem_cons_self ..)
      have hg : P * s.cTool ≤ s.confNum * (s.valLat + s.cTool) :=
        hgate s (List.mem_cons_self ..) hspec
      have hsub : (P - s.confNum) * s.cTool + s.confNum * s.cTool = P * s.cTool := by
        rw [← Nat.add_mul, Nat.sub_add_cancel hp]
      have hdist : s.confNum * (s.valLat + s.cTool) =
          s.confNum * s.valLat + s.confNum * s.cTool := Nat.mul_add _ _ _
      omega

end SpecToolIdempGate
