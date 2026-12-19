/-
  Formal Verification of Batched FSM/CFG Vocabulary Mask Caching
  and Jump-Forward Structured Decoding (JumpFSM-MaskCache).

  Pure Lean 4 (Init only): ZERO Mathlib, ZERO sorry, ZERO custom axioms.
-/

namespace JumpFSM

/-- An abstract deterministic finite-state machine over state IDs `Nat`
    and vocabulary token IDs `Nat`. -/
structure FSM where
  step : Nat -> Nat -> Option Nat

/-- A precompiled vocabulary mask for state `s` is exact if `mask s tok = true`
    iff `fsm.step s tok` is defined (`isSome`). -/
def ExactMask (fsm : FSM) (mask : Nat -> Nat -> Bool) : Prop :=
  ∀ s tok, mask s tok = true ↔ (fsm.step s tok).isSome = true

/-- Execute a sequence of tokens from state `s`. -/
def runTrace (fsm : FSM) : Nat -> List Nat -> Option Nat
  | s, [] => some s
  | s, tok :: rest =>
      match fsm.step s tok with
      | none => none
      | some s' => runTrace fsm s' rest

/-- A token trace is mask-admissible from state `s` if every chosen token
    passes the precompiled mask at the current state. -/
def MaskAdmissible (fsm : FSM) (mask : Nat -> Nat -> Bool) : Nat -> List Nat -> Prop
  | _, [] => True
  | s, tok :: rest =>
      mask s tok = true ∧
      match fsm.step s tok with
      | none => False
      | some s' => MaskAdmissible fsm mask s' rest

/-- Theorem 1: Single-step grammar validity preservation.
    Selecting any token admitted by an exact vocabulary bitset mask
    guarantees a valid FSM transition. -/
theorem masked_step_preserves_validity
    (fsm : FSM) (mask : Nat -> Nat -> Bool)
    (hExact : ExactMask fsm mask)
    (s tok : Nat) (hMask : mask s tok = true) :
    (fsm.step s tok).isSome = true :=
  (hExact s tok).mp hMask

/-- Theorem 2: Multi-step 100% grammar validity preservation.
    Any trace of tokens admitted by an exact vocabulary mask transitions
    to a valid state (never `none`). -/
theorem constrained_trace_valid
    (fsm : FSM) (mask : Nat -> Nat -> Bool)
    (hExact : ExactMask fsm mask)
    (s : Nat) (trace : List Nat)
    (hAdm : MaskAdmissible fsm mask s trace) :
    (runTrace fsm s trace).isSome = true := by
  induction trace generalizing s with
  | nil =>
      simp [runTrace]
  | cons tok rest ih =>
      rcases hAdm with ⟨hMask, hRest⟩
      have hValid := (hExact s tok).mp hMask
      cases hStep : fsm.step s tok with
      | none =>
          rw [hStep] at hValid
          simp at hValid
      | some s' =>
          rw [hStep] at hRest
          simp [runTrace, hStep]
          exact ih s' hRest

/-- State `s` is jump-forward deterministic with forced token `tok_f` and
    next state `s'` if `tok_f` is the unique token with a valid transition from `s`. -/
def UniqueTransition (fsm : FSM) (s tok_f s' : Nat) : Prop :=
  fsm.step s tok_f = some s' ∧
  ∀ tok, (fsm.step s tok).isSome = true -> tok = tok_f

/-- Theorem 3: Single-step jump-forward exact output equivalence.
    At any deterministic single-transition state, any token admitted by the
    exact vocabulary mask MUST equal the jump-forward forced token `tok_f`,
    and both land in the exact same next state `s'`. -/
theorem jump_forward_exact_equivalence
    (fsm : FSM) (mask : Nat -> Nat -> Bool)
    (hExact : ExactMask fsm mask)
    (s tok_f s' tok_llm : Nat)
    (hUnique : UniqueTransition fsm s tok_f s')
    (hMask : mask s tok_llm = true) :
    tok_llm = tok_f ∧ fsm.step s tok_llm = some s' := by
  have hSome : (fsm.step s tok_llm).isSome = true := (hExact s tok_llm).mp hMask
  have hEq : tok_llm = tok_f := hUnique.2 tok_llm hSome
  refine ⟨hEq, ?_⟩
  rw [hEq]
  exact hUnique.1

/-- A deterministic jump chain of forced tokens starting at state `s` and
    terminating at state `s_end`. -/
inductive JumpChain (fsm : FSM) : Nat -> List Nat -> Nat -> Prop where
  | nil (s : Nat) : JumpChain fsm s [] s
  | cons (s tok_f s' s_end : Nat) (rest : List Nat) :
      UniqueTransition fsm s tok_f s' ->
      JumpChain fsm s' rest s_end ->
      JumpChain fsm s (tok_f :: rest) s_end

/-- Theorem 4: Multi-token jump-forward chain exact output equivalence.
    If an LLM performs step-by-step masked decoding along a deterministic
    jump chain of the same length, it MUST emit the exact same token sequence
    and reach the exact same end state `s_end`. -/
theorem jump_chain_exact_equivalence
    (fsm : FSM) (mask : Nat -> Nat -> Bool)
    (hExact : ExactMask fsm mask)
    (s s_end : Nat) (forced llm_trace : List Nat)
    (hChain : JumpChain fsm s forced s_end)
    (hLen : llm_trace.length = forced.length)
    (hAdm : MaskAdmissible fsm mask s llm_trace) :
    llm_trace = forced ∧ runTrace fsm s llm_trace = some s_end := by
  induction hChain generalizing llm_trace with
  | nil s0 =>
      cases llm_trace with
      | nil =>
          exact ⟨rfl, rfl⟩
      | cons _ _ =>
          simp at hLen
  | cons s0 tok_f s1 s_end rest hUniq _hRestChain ih =>
      cases llm_trace with
      | nil =>
          simp at hLen
      | cons tok_llm llm_rest =>
          simp at hLen
          rcases hAdm with ⟨hMask, hAdmRest⟩
          have ⟨hTokEq, hStepEq⟩ :=
            jump_forward_exact_equivalence fsm mask hExact s0 tok_f s1 tok_llm hUniq hMask
          rw [hStepEq] at hAdmRest
          have ⟨hRestEq, hRunEq⟩ := ih llm_rest hLen hAdmRest
          refine ⟨?_, ?_⟩
          · rw [hTokEq, hRestEq]
          · simp [runTrace, hStepEq, hRunEq]

/-- Theorem 5: O(1) cached bitset lookup vs O(|V|) per-step regex scan cost dominance.
    If vocabulary size `V >= 1`, per-token regex scan cost `c_regex >= 1`,
    and cached bitset lookup/apply cost `c_cache < V * c_regex`, then
    over any batch of `B >= 1` sequences and `T >= 1` decode steps,
    cached masking strictly reduces total masking work. -/
theorem bitset_lookup_beats_vocab_scan
    (B T V c_regex c_cache : Nat)
    (hB : B >= 1) (hT : T >= 1)
    (hCost : c_cache < V * c_regex) :
    B * T * c_cache < B * T * (V * c_regex) := by
  have hBT : 0 < B * T := Nat.mul_pos hB hT
  exact Nat.mul_lt_mul_of_pos_left hCost hBT

/-- Theorem 6: Exact decode-step conservation and reduction under jump-forward.
    When `J <= T` tokens out of `T` total output tokens are emitted via
    deterministic jump-forward, the required LLM autoregressive forward passes
    `F = T - J` satisfy `F + J = T` and `F <= T`. -/
theorem decode_step_conservation
    (T J : Nat) (hJ : J <= T) :
    (T - J) + J = T ∧ T - J <= T := by
  exact ⟨Nat.sub_add_cancel hJ, Nat.sub_le T J⟩

/-- Theorem 7: Decode-step reduction ratio threshold.
    When deterministic jump-forward tokens satisfy `k * J >= (k - 1) * T`
    (equivalently, at most `1/k` of tokens require LLM forward passes, e.g. `k = 2`
    for >=50% structural tokens), the LLM forward passes `T - J` satisfy
    `k * (T - J) <= T`. -/
theorem decode_step_reduction_ratio
    (T J k : Nat) (_hJ : J <= T) (hk : k >= 1)
    (hFrac : (k - 1) * T <= k * J) :
    k * (T - J) <= T := by
  have hSub : k * (T - J) = k * T - k * J := Nat.mul_sub_left_distrib k T J
  rw [hSub]
  have hSplit : (k - 1) * T + T = k * T := by
    have h1 : (k - 1) * T + 1 * T = (k - 1 + 1) * T := (Nat.add_mul (k - 1) 1 T).symm
    rw [Nat.one_mul, Nat.sub_add_cancel hk] at h1
    exact h1
  have hLe : k * T <= k * J + T := by
    rw [← hSplit]
    exact Nat.add_le_add_right hFrac T
  exact Nat.sub_le_of_le_add (by rw [Nat.add_comm]; exact hLe)

/-- Exact bitset word count (64-bit words) for vocabulary size `V`. -/
def bitsetWords (V : Nat) : Nat := (V + 63) / 64

/-- Exact cache footprint in bytes for `S` FSM states and vocabulary size `V`. -/
def maskCacheBytes (S V : Nat) : Nat := S * bitsetWords V * 8

/-- Theorem 8: Precompiled bitset cache memory bound and budget feasibility.
    If each state's bitset (`bitsetWords V * 8` bytes) fits `S` states within
    memory budget `M_budget`, and `S' <= S`, then `maskCacheBytes S' V <= M_budget`,
    and every vocabulary token `0 <= tok < V` maps to a word index strictly below
    `bitsetWords V`. -/
theorem batch_mask_cache_memory_and_indexing
    (S S' V M_budget tok : Nat)
    (hS : S' <= S)
    (hFit : maskCacheBytes S V <= M_budget)
    (hTok : tok < V) :
    maskCacheBytes S' V <= M_budget ∧ tok / 64 < bitsetWords V := by
  constructor
  · unfold maskCacheBytes at *
    have h1 : S' * bitsetWords V <= S * bitsetWords V :=
      Nat.mul_le_mul_right (bitsetWords V) hS
    have h2 : S' * bitsetWords V * 8 <= S * bitsetWords V * 8 :=
      Nat.mul_le_mul_right 8 h1
    exact Nat.le_trans h2 hFit
  · unfold bitsetWords
    have hAdd : tok + 64 <= V + 63 := by
      have : tok + 1 <= V := hTok
      omega
    have hDiv : (tok + 64) / 64 <= (V + 63) / 64 := Nat.div_le_div_right hAdd
    have hStep : (tok + 64) / 64 = tok / 64 + 1 := by omega
    rw [hStep] at hDiv
    exact hDiv

/-- Theorem 9: Precompilation amortization break-even condition.
    Over `N` requests of `T` steps each, precompiling the FSM mask cache
    at one-time cost `C_compile` with per-step cost `c_cached` beats
    uncached per-step cost `c_uncached` (`c_cached <= c_uncached`) whenever
    `C_compile <= N * T * (c_uncached - c_cached)`. -/
theorem amortized_compile_breakeven
    (C_compile N T c_cached c_uncached : Nat)
    (hOrd : c_cached <= c_uncached)
    (hBreak : C_compile <= N * T * (c_uncached - c_cached)) :
    C_compile + N * T * c_cached <= N * T * c_uncached := by
  have hDist : N * T * (c_uncached - c_cached) + N * T * c_cached = N * T * c_uncached := by
    rw [← Nat.mul_add]
    rw [Nat.sub_add_cancel hOrd]
  have hAdd := Nat.add_le_add_right hBreak (N * T * c_cached)
  rw [hDist] at hAdd
  exact hAdd

/-- Theorem 10: Strict validity dominance over unconstrained sampling.
    If unconstrained decoding produces `E >= 1` schema-invalid outputs out of `N`
    requests (`E <= N`), then FSM-constrained decoding (`N` valid outputs)
    strictly dominates unconstrained valid output count (`N - E < N`). -/
theorem unconstrained_validity_strictly_worse
    (N E : Nat) (hE : E >= 1) (hLe : E <= N) :
    N - E < N := by
  omega

end JumpFSM
