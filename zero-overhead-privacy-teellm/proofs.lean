/-
Machine-checked Lean 4 core proofs for `zero-overhead-privacy-teellm/`.
Uses pure Lean 4.36.0 core (`Init`) only — zero Mathlib, zero `sorry`, zero custom axioms.

Theorems proved:
  1. `coalescing_amortizes_fixed_overhead`:
     Coalescing `n >= 2` small encrypted transfers into a single slab strictly reduces
     total transfer latency by `(n - 1) * l_fix > 0` compared to uncoalesced transfers.
  2. `coalescing_slab_overhead_bound`:
     When slab payload time `t_slab` satisfies `l_fix * S <= eps * t_slab`, the fixed
     AES-GCM/DMA setup overhead is bounded by `eps / S` of payload time.
  3. `double_buffered_pipeline_beats_blocking`:
     For `K >= 2` chunks, `K`-chunk double-buffered crypto-compute pipelining strictly
     beats unpipelined blocking execution (exact `K`-scaled makespan inequality).
  4. `double_buffered_hiding_overhead_bound`:
     In the compute-bound hiding regime (`t_dma <= t_comp`), `K`-chunk double buffering
     bounds exposed TEE transfer overhead to at most `1 / K` of pure compute time.
  5. `nvlink5_teeio_dominates_h100_bounce`:
     Blackwell NVLink-5 TEE-I/O hardware-attested switch domain (avoiding host/SM
     bounce-buffer setup `l_bounce > 0` with strictly lower link time `t_nv5 < t_h100_cc`)
     strictly dominates H100 CC multi-GPU collective latency.
  6. `q_enckv_bandwidth_and_latency_reduction`:
     Quantized encrypted KV offload (`Q-EncKV`) with compression ratio `r >= 2` and
     bounded per-page AAD metadata strictly reduces encrypted KV transfer latency vs
     uncompressed BF16 encrypted offload.
  7. `tee_dominates_fhe_throughput`:
     A hardware TEE with `<= 6%` overhead (`100 * t_ovh <= 6 * t_base`) strictly
     dominates full-LLM FHE (`t_fhe >= 10000 * t_base`) by more than `9000x`.
  8. `session_attestation_amortization`:
     Caching remote hardware attestation across a multi-tenant LoRA session of `M >= 2`
     requests strictly saves `(M - 1) * t_att > 0` latency and bounds per-request
     amortized attestation cost whenever `t_att <= M * t_budget`.
-/

namespace ZeroOverheadPrivacyTeeLLM

/-- Theorem 1 (Coalescing Amortizes Fixed Crypto/DMA Setup Latency):
    Sending `n >= 2` encrypted chunks individually pays `n * (l_fix + t_pay)`,
    which is strictly greater than coalescing them into one slab `l_fix + n * t_pay`,
    with exact latency savings `(n - 1) * l_fix > 0`. -/
theorem coalescing_amortizes_fixed_overhead
    (n l_fix t_pay : Nat)
    (h_n : 2 ≤ n)
    (h_fix : 0 < l_fix) :
    l_fix + n * t_pay + (n - 1) * l_fix = n * (l_fix + t_pay) ∧
      l_fix + n * t_pay < n * (l_fix + t_pay) := by
  have h_dist : n * (l_fix + t_pay) = n * l_fix + n * t_pay := Nat.mul_add n l_fix t_pay
  have h_split : l_fix + (n - 1) * l_fix = n * l_fix := by
    have h_eq : 1 + (n - 1) = n := by omega
    calc
      l_fix + (n - 1) * l_fix = 1 * l_fix + (n - 1) * l_fix := by rw [Nat.one_mul]
      _ = (1 + (n - 1)) * l_fix := by rw [Nat.add_mul]
      _ = n * l_fix := by rw [h_eq]
  have h_save_pos : 0 < (n - 1) * l_fix := by
    have h_n1 : 0 < n - 1 := by omega
    exact Nat.mul_pos h_n1 h_fix
  constructor
  · omega
  · omega

/-- Theorem 2 (Adaptive Coalescing Slab Overhead Bound):
    If slab payload time `t_slab` satisfies `l_fix * S <= eps * t_slab` (for scale `S > 0`),
    then total slab transfer time `l_fix + t_slab` satisfies
    `(l_fix + t_slab) * S <= (S + eps) * t_slab`, bounding relative setup tax by `eps / S`. -/
theorem coalescing_slab_overhead_bound
    (l_fix t_slab eps S : Nat)
    (h_slab : l_fix * S ≤ eps * t_slab) :
    (l_fix + t_slab) * S ≤ (S + eps) * t_slab := by
  have h_lhs : (l_fix + t_slab) * S = l_fix * S + t_slab * S := Nat.add_mul l_fix t_slab S
  have h_rhs : (S + eps) * t_slab = S * t_slab + eps * t_slab := Nat.add_mul S eps t_slab
  have h_comm : t_slab * S = S * t_slab := Nat.mul_comm t_slab S
  omega

/-- Theorem 3 (`CoalescedPipe-TEE` Double-Buffered Pipelining Strictly Beats Blocking):
    For `K >= 2` chunks, positive compute `t_comp > 0` and crypto-DMA `t_dma > 0`,
    the `K`-scaled double-buffered makespan `K * max t_comp t_dma + min t_comp t_dma`
    is strictly less than the `K`-scaled blocking makespan `K * (t_comp + t_dma)`. -/
theorem double_buffered_pipeline_beats_blocking
    (K t_comp t_dma : Nat)
    (h_K : 2 ≤ K)
    (h_comp : 0 < t_comp)
    (h_dma : 0 < t_dma) :
    K * max t_comp t_dma + min t_comp t_dma < K * (t_comp + t_dma) := by
  have h_sum : max t_comp t_dma + min t_comp t_dma = t_comp + t_dma := by
    by_cases h : t_comp ≤ t_dma
    · rw [Nat.max_eq_right h, Nat.min_eq_left h]
      omega
    · have h' : t_dma ≤ t_comp := by omega
      rw [Nat.max_eq_left h', Nat.min_eq_right h']
  have h_min_pos : 0 < min t_comp t_dma := by
    by_cases h : t_comp ≤ t_dma
    · rw [Nat.min_eq_left h]; exact h_comp
    · have h' : t_dma ≤ t_comp := by omega
      rw [Nat.min_eq_right h']; exact h_dma
  have h_dist : K * (t_comp + t_dma) = K * max t_comp t_dma + K * min t_comp t_dma := by
    rw [← h_sum, Nat.mul_add]
  have h_lt : 1 * min t_comp t_dma < K * min t_comp t_dma :=
    Nat.mul_lt_mul_of_pos_right (by omega) h_min_pos
  rw [Nat.one_mul] at h_lt
  omega

/-- Theorem 4 (Double-Buffered Crypto-Compute Hiding Overhead Bound `<= 1 / K`):
    In the compute-bound hiding regime (`t_dma <= t_comp`), the `K`-scaled double-buffered
    makespan `K * t_comp + t_dma` is bounded above by `(K + 1) * t_comp`, proving that
    exposed TEE overhead never exceeds `1 / K` of pure compute time. -/
theorem double_buffered_hiding_overhead_bound
    (K t_comp t_dma : Nat)
    (h_hide : t_dma ≤ t_comp) :
    K * t_comp + t_dma ≤ (K + 1) * t_comp := by
  have h_rhs : (K + 1) * t_comp = K * t_comp + 1 * t_comp := Nat.add_mul K 1 t_comp
  rw [Nat.one_mul] at h_rhs
  omega

/-- Theorem 5 (Blackwell NVLink-5 TEE-I/O Strictly Dominates H100 CC Bounce-Buffer):
    For any multi-GPU collective where NVLink-5 TEE-I/O link time `t_nv5 < t_h100_cc`
    and H100 CC incurs additional bounce-buffer/crypto-launch overhead `l_bounce > 0`,
    total collective latency satisfies `t_nv5 + l_bounce < t_h100_cc + l_bounce` and
    `t_nv5 < t_h100_cc + l_bounce`. -/
theorem nvlink5_teeio_dominates_h100_bounce
    (t_nv5 t_h100_cc l_bounce : Nat)
    (h_bw : t_nv5 < t_h100_cc)
    (h_bounce : 0 < l_bounce) :
    t_nv5 < t_h100_cc + l_bounce ∧ t_nv5 + l_bounce < t_h100_cc + l_bounce := by
  constructor
  · omega
  · omega

/-- Theorem 6 (`Q-EncKV` Quantized Encrypted KV Transfer Latency Reduction):
    If quantization compresses KV transfer time by factor `r >= 2` (`r * t_q <= t_orig`)
    and per-page AAD + quantize overhead `t_meta` satisfies `r * t_meta < (r - 1) * t_orig`,
    then `Q-EncKV` total transfer time `t_q + t_meta` is strictly less than uncompressed
    encrypted BF16 transfer time `t_orig`. -/
theorem q_enckv_bandwidth_and_latency_reduction
    (r t_q t_orig t_meta : Nat)
    (h_r : 2 ≤ r)
    (h_comp : r * t_q ≤ t_orig)
    (h_meta : r * t_meta < (r - 1) * t_orig) :
    t_q + t_meta < t_orig := by
  have h_r_pos : 0 < r := by omega
  have h_add : r * (t_q + t_meta) = r * t_q + r * t_meta := Nat.mul_add r t_q t_meta
  have h_split : t_orig + (r - 1) * t_orig = r * t_orig := by
    have h_eq : 1 + (r - 1) = r := by omega
    calc
      t_orig + (r - 1) * t_orig = 1 * t_orig + (r - 1) * t_orig := by rw [Nat.one_mul]
      _ = (1 + (r - 1)) * t_orig := by rw [Nat.add_mul]
      _ = r * t_orig := by rw [h_eq]
  have h_scaled : r * (t_q + t_meta) < r * t_orig := by omega
  exact Nat.lt_of_mul_lt_mul_left h_scaled

/-- Theorem 7 (Hardware TEE vs Full-LLM FHE Throughput Dominance `> 9000x`):
    If hardware TEE per-token latency `t_tee = t_base + t_ovh` has at most `6%` overhead
    (`100 * t_ovh <= 6 * t_base`) while full-LLM FHE incurs at least `10000x` slowdown
    (`10000 * t_base <= t_fhe`), then for any `t_base > 0`, `9000 * t_tee < t_fhe`. -/
theorem tee_dominates_fhe_throughput
    (t_base t_ovh t_fhe : Nat)
    (h_pos : 0 < t_base)
    (h_tee_ovh : 100 * t_ovh ≤ 6 * t_base)
    (h_fhe : 10000 * t_base ≤ t_fhe) :
    9000 * (t_base + t_ovh) < t_fhe := by
  have h_tee_100 : 100 * (t_base + t_ovh) ≤ 106 * t_base := by omega
  have h_mul90 : 90 * (100 * (t_base + t_ovh)) ≤ 90 * (106 * t_base) :=
    Nat.mul_le_mul_left 90 h_tee_100
  omega

/-- Theorem 8 (Multi-Tenant LoRA Session Attestation Amortization):
    For a tenant session serving `M >= 2` requests with remote attestation latency
    `t_att > 0` and encrypted adapter swap time `t_swap`, session-cached attestation
    strictly saves `(M - 1) * t_att > 0` total latency vs per-request re-attestation,
    and bounds amortized attestation latency by `t_budget` whenever `t_att <= M * t_budget`. -/
theorem session_attestation_amortization
    (M t_att t_swap t_budget : Nat)
    (h_M : 2 ≤ M)
    (h_att : 0 < t_att)
    (h_bud : t_att ≤ M * t_budget) :
    t_att + M * t_swap + (M - 1) * t_att = M * (t_att + t_swap) ∧
      t_att + M * t_swap < M * (t_att + t_swap) ∧
      t_att + M * t_swap ≤ M * (t_budget + t_swap) := by
  have h_dist1 : M * (t_att + t_swap) = M * t_att + M * t_swap := Nat.mul_add M t_att t_swap
  have h_dist2 : M * (t_budget + t_swap) = M * t_budget + M * t_swap := Nat.mul_add M t_budget t_swap
  have h_split : t_att + (M - 1) * t_att = M * t_att := by
    have h_eq : 1 + (M - 1) = M := by omega
    calc
      t_att + (M - 1) * t_att = 1 * t_att + (M - 1) * t_att := by rw [Nat.one_mul]
      _ = (1 + (M - 1)) * t_att := by rw [Nat.add_mul]
      _ = M * t_att := by rw [h_eq]
  have h_save_pos : 0 < (M - 1) * t_att := Nat.mul_pos (by omega) h_att
  refine ⟨?_, ?_, ?_⟩
  · omega
  · omega
  · omega

end ZeroOverheadPrivacyTeeLLM
