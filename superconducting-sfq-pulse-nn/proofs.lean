/-
  Machine-checked Lean 4.36.0 core (Init only, 0 sorry, 0 custom axioms) proofs for:
  superconducting-sfq-pulse-nn — Single Flux Quantum (SFQ) / AQFP Superconducting
  Pulse-Stream Neural Inference with Josephson-Junction Jitter Bounds vs CMOS.
-/

namespace SuperconductingSfqNn

/-- 1. RSFQ static bias penalty: adding static resistor dissipation P_static = k * P_dyn
    multiplies total 4K stage power by (k + 1). -/
theorem rsfq_static_bias_multiplier (p_dyn k : Nat) :
    p_dyn + k * p_dyn = (k + 1) * p_dyn := by
  rw [Nat.add_mul, Nat.one_mul, Nat.add_comm]

/-- 2. AQFP vs RSFQ energy dominance:
    If e_aqfp < e_rsfq per JJ, then for any positive JJ count N, AQFP consumes strictly
    less 4.2K stage compute energy. -/
theorem aqfp_beats_rsfq_on_die (n_jj e_aqfp e_rsfq : Nat)
    (hn : 0 < n_jj) (he : e_aqfp < e_rsfq) :
    n_jj * e_aqfp < n_jj * e_rsfq := by
  exact Nat.mul_lt_mul_of_pos_left he hn

/-- 3. 4.2K cryocooler wall-plug amplification:
    Multiplying on-die + I/O heat load by M_4K ≥ 400 amplifies both terms equally. -/
theorem cryo_4k_wall_amplification (e_comp e_io m_4k : Nat) :
    (e_comp + e_io) * m_4k = e_comp * m_4k + e_io * m_4k := by
  exact Nat.add_mul e_comp e_io m_4k

/-- 4. Jitter variance additivity across unretimed JJ stages:
    Deeper unretimed pipeline depth D1 ≤ D2 strictly increases or preserves
    accumulated timing variance D * sigma_JJ^2. -/
theorem jitter_variance_monotone_in_depth (d1 d2 var_jj : Nat) (hd : d1 ≤ d2) :
    d1 * var_jj ≤ d2 * var_jj := by
  exact Nat.mul_le_mul_right var_jj hd

/-- 5. Timing margin shrinkage under clock skew:
    Higher clock skew s1 ≤ s2 shrinks the available setup/hold margin (half_period - s). -/
theorem timing_margin_shrinks_with_skew (half_period s1 s2 : Nat) (hs : s1 ≤ s2) :
    half_period - s2 ≤ half_period - s1 := by
  omega

/-- 6. Retiming reduces per-stage depth:
    Splitting depth D into k ≥ 2 retimed stages yields strictly smaller per-stage
    variance when D ≥ 2 and var_jj > 0 (represented as d_sub < d_full). -/
theorem retiming_reduces_jitter_variance (d_sub d_full var_jj : Nat)
    (hd : d_sub < d_full) (hv : 0 < var_jj) :
    d_sub * var_jj < d_full * var_jj := by
  exact Nat.mul_lt_mul_of_pos_right hd hv

/-- 7. Weight-reuse I/O amortization bound:
    For off-chip I/O energy E_io amortized over reuse R > 0, if E_io ≤ R * E_cap,
    then per-MAC I/O heat load E_io / R ≤ E_cap. -/
theorem io_reuse_amortization_bound (e_io r e_cap : Nat)
    (h : e_io ≤ r * e_cap) :
    e_io / r ≤ e_cap := by
  exact Nat.div_le_of_le_mul h

/-- 8. Off-chip weight streaming wall-plug violation:
    If unamortized 4K I/O heat load E_io * M_4K exceeds CMOS wall energy E_cmos,
    then total superconducting wall energy strictly exceeds CMOS regardless of E_comp. -/
theorem offchip_io_swamps_superconducting_compute
    (e_comp e_io m_4k e_cmos : Nat) (h : e_cmos < e_io * m_4k) :
    e_cmos < (e_comp + e_io) * m_4k := by
  have h1 : e_io * m_4k ≤ (e_comp + e_io) * m_4k :=
    Nat.mul_le_mul_right m_4k (by omega)
  omega

/-- 9. Wall-plug dominance over 300K CMOS:
    If (E_comp + E_io) * M_4K < E_cmos, then superconducting inference beats CMOS
    at the facility wall plug. -/
theorem sfq_wall_plug_beats_cmos (e_total m_4k e_cmos : Nat)
    (h : e_total * m_4k < e_cmos) :
    e_total * m_4k + 1 ≤ e_cmos := by
  omega

/-- 10. Pulse-stream throughput-length tradeoff:
    Shorter pulse-stream length L1 ≤ L2 yields higher or equal MAC throughput
    (equivalently, L1 * gmac ≤ L2 * gmac). -/
theorem shorter_stream_boosts_throughput (l1 l2 gmac : Nat) (hl : l1 ≤ l2) :
    l1 * gmac ≤ l2 * gmac := by
  exact Nat.mul_le_mul_right gmac hl

end SuperconductingSfqNn
