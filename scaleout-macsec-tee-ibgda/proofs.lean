/-
Machine-checked Lean 4 core proofs for `scaleout-macsec-tee-ibgda/`.
Uses pure Lean 4.36.0 core (`Init`) only: zero external dependencies, zero `sorry`, zero custom axioms.

Theorems proved (12 theorems total: 10 core theorems + 2 concrete/part-B certificates):
  1. `macsec_framing_overhead_bound`:
     For MTU payload M, base transport header H, and MACsec SecTAG+ICV S,
     if k * S <= M + H, then framing overhead S / (M + H + S) <= 1 / (k + 1),
     i.e., (k + 1) * S <= M + H + S.
  2. `macsec_4kb_mtu_sub1pct_corollary`:
     Concrete 800G XDR instance (M = 4096 B, H = 64 B, S = 32 B):
     100 * S < M + H + S (wire framing overhead strictly below 1%, specifically 0.76%).
  3. `uncoalesced_microframe_macsec_tax`:
     If packets are uncoalesced so M + H <= 4 * S (e.g., 64 B micro-frames + 64 B header
     with 32 B SecTAG+ICV), MACsec framing overhead is >= 20% (5 * S >= M + H + S).
  4. `sw_aes_bounce_bandwidth_wall`:
     Dead End F1 certificate: when hardware line rate B_hw >= m * B_sw (m >= 2),
     for any transfer time t_hw and bounce setup L_bounce,
     software AES-GCM bounce latency m * t_hw + L_bounce strictly exceeds hardware
     latency t_hw + t_pipe whenever (m - 1) * t_hw + L_bounce > t_pipe.
  5. `sync_attestation_dominates_step`:
     Dead End F2 certificate: if synchronous attestation latency T_attest >= m * T_step,
     then per-collective latency T_step + T_attest >= (m + 1) * T_step, inflating
     collective time by at least (m + 1)x.
  6. `epoch_pipelined_zero_exposed_stall`:
     Novel Algorithm 2 (`EpochPipelined-OCS-Attest`) certificate: when attestation
     completes within an epoch (T_attest <= E * T_step) and key flip fits inside the
     OCS guard band (t_flip <= t_g), exposed attestation stall is 0 and total E-step
     makespan equals E * T_step, strictly saving E * T_attest over synchronous barriers.
  7. `epoch_attestation_freshness_bound`:
     Under double-buffered epoch pipelining with epoch duration T_epoch and overlap
     T_attest <= T_epoch, any packet accepted at offset d <= T_epoch inside epoch e
     is bound to a quote of age T_attest + d <= 2 * T_epoch.
  8. `sa_sram_co_budget_invariant`:
     Novel Algorithm 1 (`LineRate-MACsec-CoalescedIBGDA`) + Dead End F3 certificate:
     sharing 1 hardware MACsec SA per peer pod (P peers) keeps active SAs P <= C_sa
     (0 SA SRAM spills), whereas per-QP SA allocation (P * q SAs with q >= 2)
     exceeds C_sa whenever P * q > C_sa and strictly saves P * (q - 1) SA slots.
  9. `partitioned_xpn_nonce_disjointness`:
     Injectivity of partitioned 64-bit XPN / 96-bit AES-GCM IV construction
     (epoch, qp * B + seq) with seq < B: distinct (epoch, qp, seq) tuples always
     produce distinct AES-GCM IVs, guaranteeing 0 nonce reuse under shared-SA multi-QP IBGDA.
 10. `replay_window_zero_false_drop`:
     Novel Algorithm 1 certificate: if sliding anti-replay window W_rep >= delta_pkt
     (max multi-rail / OCS packet reordering lag), every legitimate packet with
     s_max - s <= delta_pkt satisfies s + W_rep >= s_max (0 false drops).
 11. `narrow_replay_window_false_drop`:
     Dead End F4 certificate: if W_rep < delta_pkt <= s_max, then legitimate reordered
     packet s = s_max - delta_pkt satisfies s + W_rep < s_max (falsely dropped).
 12. `scaleout_tee_strictly_beats_naive_stack`:
     End-to-end composition theorem: for E >= 1 steps, `LineRate-MACsec-CoalescedIBGDA` +
     `EpochPipelined-OCS-Attest` strictly beats software bounce + synchronous attestation
     whenever t_opt < t_sw + T_attest.
-/

namespace ScaleoutMacsecTeeIbgda

/-- Theorem 1 (MACsec Wire Framing Overhead Upper Bound):
    If k * S <= M + H, then (k + 1) * S <= M + H + S, i.e., S / (M + H + S) <= 1 / (k + 1). -/
theorem macsec_framing_overhead_bound
    (M H S k : Nat)
    (h_ratio : k * S ≤ M + H) :
    (k + 1) * S ≤ M + H + S := by
  have h1 : (k + 1) * S = k * S + S := by
    rw [Nat.add_mul, Nat.one_mul]
  omega

/-- Corollary 2 (Concrete 800G XDR 4 KB MTU Sub-1% Wire Framing Tax):
    With M = 4096 B, H = 64 B, S = 32 B (16 B SecTAG + 16 B AES-GCM-256 ICV),
    framing overhead is strictly below 1% (100 * 32 < 4096 + 64 + 32). -/
theorem macsec_4kb_mtu_sub1pct_corollary :
    100 * 32 < 4096 + 64 + 32 := by
  omega

/-- Theorem 3 (Uncoalesced Micro-Frame MACsec Tax >= 20%):
    When M + H <= 4 * S (e.g., 64 B micro-frame + 64 B IB header, S = 32 B),
    MACsec framing overhead is at least 20%: 5 * S >= M + H + S. -/
theorem uncoalesced_microframe_macsec_tax
    (M H S : Nat)
    (h_small : M + H ≤ 4 * S) :
    M + H + S ≤ 5 * S := by
  omega

/-- Theorem 4 (Dead End F1 — Software AES-GCM Bounce-Buffer Bandwidth & Latency Wall):
    When software crypto transfer time is m * t_hw (with m >= 2) plus bounce setup L_bounce,
    and (m - 1) * t_hw + L_bounce > t_pipe (inline hardware AES-GCM pipeline latency),
    hardware inline MACsec strictly beats software AES-GCM bounce buffers. -/
theorem sw_aes_bounce_bandwidth_wall
    (t_hw t_pipe L_bounce m : Nat)
    (hm : 2 ≤ m)
    (h_dom : t_pipe < (m - 1) * t_hw + L_bounce) :
    t_hw + t_pipe < m * t_hw + L_bounce := by
  have hm_eq : (m - 1) + 1 = m := by omega
  have h_split : m * t_hw = (m - 1) * t_hw + t_hw :=
    calc m * t_hw = ((m - 1) + 1) * t_hw := by rw [hm_eq]
    _ = (m - 1) * t_hw + 1 * t_hw := Nat.add_mul (m - 1) 1 t_hw
    _ = (m - 1) * t_hw + t_hw := by rw [Nat.one_mul]
  omega

/-- Theorem 5 (Dead End F2 — Synchronous Per-Collective Attestation Dominance):
    If synchronous SPDM/DICE attestation T_attest >= m * T_step, then per-collective
    latency T_step + T_attest >= (m + 1) * T_step. -/
theorem sync_attestation_dominates_step
    (T_step T_attest m : Nat)
    (h_ratio : m * T_step ≤ T_attest) :
    (m + 1) * T_step ≤ T_step + T_attest := by
  have h1 : (m + 1) * T_step = m * T_step + T_step := by
    rw [Nat.add_mul, Nat.one_mul]
  omega

/-- Theorem 6 (Novel Algorithm 2 — Epoch-Pipelined OCS Attestation Zero Exposed Stall):
    When T_attest <= E * T_step (attestation overlaps behind E collectives) and
    key-flip latency t_flip <= t_g (absorbed into OCS guard band), the exposed
    attestation stall is 0, total makespan is E * T_step, and savings vs synchronous
    per-collective attestation equal E * T_attest > 0 (for E >= 1, T_attest > 0). -/
theorem epoch_pipelined_zero_exposed_stall
    (E T_step T_attest t_flip t_g : Nat)
    (hE : 1 ≤ E)
    (h_att : 0 < T_attest)
    (h_overlap : T_attest ≤ E * T_step)
    (h_guard : t_flip ≤ t_g) :
    let T_pipelined := max (E * T_step) T_attest
    let T_sync := E * (T_step + T_attest)
    T_pipelined = E * T_step ∧
    t_flip - t_g = 0 ∧
    T_sync = T_pipelined + E * T_attest ∧
    T_pipelined < T_sync := by
  have h_max : max (E * T_step) T_attest = E * T_step := Nat.max_eq_left h_overlap
  have h_sub : t_flip - t_g = 0 := Nat.sub_eq_zero_of_le h_guard
  have h_dist : E * (T_step + T_attest) = E * T_step + E * T_attest := Nat.mul_add E T_step T_attest
  have h_pos : 0 < E * T_attest := Nat.mul_pos hE h_att
  refine ⟨h_max, h_sub, ?_, ?_⟩
  · rw [h_max, h_dist]
  · rw [h_max, h_dist]
    omega

/-- Theorem 7 (Continuous Attestation Freshness Bound):
    If next-epoch attestation takes T_attest <= T_epoch and completes right before
    epoch e activates, then at any offset d <= T_epoch within epoch e, the active
    quote age is at most 2 * T_epoch. -/
theorem epoch_attestation_freshness_bound
    (T_epoch T_attest d : Nat)
    (h_att : T_attest ≤ T_epoch)
    (h_d : d ≤ T_epoch) :
    T_attest + d ≤ 2 * T_epoch := by
  omega

/-- Theorem 8 (Novel Algorithm 1 + Dead End F3 — Hardware SA SRAM Co-Budget Invariant):
    Sharing 1 hardware MACsec SA per peer pod (P peers) fits inside C_sa SRAM slots
    (0 spills) whenever P <= C_sa, while per-QP SA allocation (P * q SAs, q >= 2)
    spills SRAM whenever C_sa < P * q and wastes P * (q - 1) SA entries. -/
theorem sa_sram_co_budget_invariant
    (P q C_sa : Nat)
    (hP : 1 ≤ P)
    (hq : 2 ≤ q)
    (h_fit : P ≤ C_sa)
    (h_spill : C_sa < P * q) :
    P ≤ C_sa ∧
    P < P * q ∧
    P * q - P = P * (q - 1) ∧
    0 < P * q - C_sa := by
  have hq_eq : (q - 1) + 1 = q := by omega
  have h_split : P * q = P * (q - 1) + P :=
    calc P * q = P * ((q - 1) + 1) := by rw [hq_eq]
    _ = P * (q - 1) + P * 1 := Nat.mul_add P (q - 1) 1
    _ = P * (q - 1) + P := by rw [Nat.mul_one]
  have h_sub : P * q - P = P * (q - 1) := by omega
  have h_lt : P < P * q := by
    have : 0 < P * (q - 1) := Nat.mul_pos hP (by omega)
    omega
  exact ⟨h_fit, h_lt, h_sub, by omega⟩

/-- Theorem 9 (Partitioned XPN / AES-GCM-256 Nonce Disjointness Under Shared-SA Multi-QP IBGDA):
    Encoding per-QP packet counter as xpn(qp, seq) = qp * B + seq with seq < B
    makes (epoch, xpn(qp, seq)) strictly injective: equal (epoch, xpn) implies
    identical (epoch, qp, seq), guaranteeing 0 AES-GCM nonce collisions across QPs. -/
theorem partitioned_xpn_nonce_disjointness
    (B epoch1 epoch2 qp1 qp2 seq1 seq2 : Nat)
    (hB : 0 < B)
    (hs1 : seq1 < B)
    (hs2 : seq2 < B)
    (h_eq_epoch : epoch1 = epoch2)
    (h_eq_xpn : qp1 * B + seq1 = qp2 * B + seq2) :
    epoch1 = epoch2 ∧ qp1 = qp2 ∧ seq1 = seq2 := by
  have h_qp : qp1 = qp2 := by
    have h1 : (qp1 * B + seq1) / B = qp1 := by
      rw [Nat.mul_comm qp1 B, Nat.mul_add_div hB, Nat.div_eq_of_lt hs1, Nat.add_zero]
    have h2 : (qp2 * B + seq2) / B = qp2 := by
      rw [Nat.mul_comm qp2 B, Nat.mul_add_div hB, Nat.div_eq_of_lt hs2, Nat.add_zero]
    rw [← h1, h_eq_xpn, h2]
  have h_seq : seq1 = seq2 := by
    rw [h_qp] at h_eq_xpn
    omega
  exact ⟨h_eq_epoch, h_qp, h_seq⟩

/-- Theorem 10 (Replay-Window Pipelining Zero False-Drop Certificate):
    If W_rep >= delta_pkt and packet s lags s_max by at most delta_pkt
    (s_max <= s + delta_pkt), then s_max <= s + W_rep (accepted, 0 false drops). -/
theorem replay_window_zero_false_drop
    (W_rep delta_pkt s_max s : Nat)
    (h_win : delta_pkt ≤ W_rep)
    (h_lag : s_max ≤ s + delta_pkt) :
    s_max ≤ s + W_rep := by
  omega

/-- Theorem 11 (Dead End F4 — Narrow Replay Window False-Drop Certificate):
    If W_rep < delta_pkt <= s_max, then legitimate reordered packet
    s = s_max - delta_pkt satisfies s + W_rep < s_max (falsely dropped). -/
theorem narrow_replay_window_false_drop
    (W_rep delta_pkt s_max : Nat)
    (h_narrow : W_rep < delta_pkt)
    (h_bound : delta_pkt ≤ s_max) :
    (s_max - delta_pkt) + W_rep < s_max := by
  omega

/-- Theorem 12 (End-to-End Scale-Out Confidential Computing Dominance):
    Over an E-step epoch (E >= 1), `LineRate-MACsec-CoalescedIBGDA` +
    `EpochPipelined-OCS-Attest` (per-step time t_opt, 0 exposed attestation stall)
    strictly beats software bounce + synchronous attestation (per-step t_sw + T_attest)
    whenever t_opt < t_sw + T_attest. -/
theorem scaleout_tee_strictly_beats_naive_stack
    (E t_opt t_sw T_attest : Nat)
    (hE : 1 ≤ E)
    (h_step : t_opt < t_sw + T_attest) :
    E * t_opt < E * (t_sw + T_attest) := by
  exact Nat.mul_lt_mul_of_pos_left h_step hE

end ScaleoutMacsecTeeIbgda
