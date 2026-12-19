/-
  Formal Lean 4 Proofs for Golomb-Rice & Gap Coding of Sparse CSR/BSR Indices
  Pure Lean 4 (`Init` only — zero external dependencies, zero incomplete proofs, zero custom axioms).

  Proves:
    1. Exact Golomb-Rice quotient-remainder bijection: q * 2^k + r = n with r < 2^k
    2. Uniqueness of the (q, r) decomposition for M = 2^k
    3. Exact streaming unary quotient encode/decode round-trip
    4. Prefix-free property of unary quotient codes
    5. Exact k-bit fixed binary remainder encode/decode round-trip
    6. Full bit-exact streaming Golomb-Rice encode/decode round-trip
    7. Exact Golomb-Rice bit-length formula: (n / 2^k) + 1 + k
    8. Strict bit-length dominance over INT32: (n / 2^k) + 1 + k < 32 for small gaps
    9. 4x compression regime vs INT32 (<= 8 bits/index)
   10. Exact lossless gap-encoding / prefix-sum decoding bijection on strictly increasing indices
   11. Pure-unary specialization at k = 0 (optimal for 50% sparsity)
   12. Monotonicity of Golomb-Rice bit length in gap size n
-/

namespace GolombRiceSparseIndex

/-- Golomb-Rice bit length for non-negative integer n with parameter k (M = 2^k). -/
def grBitLen (k n : Nat) : Nat :=
  n / (2 ^ k) + 1 + k

/-- Unary encoder for quotient q: q copies of `true` (1) followed by `false` (0). -/
def unaryEncode : Nat → List Bool
  | 0 => [false]
  | q + 1 => true :: unaryEncode q

/-- Streaming unary decoder returning (quotient, remaining_bits). -/
def unaryDecode : List Bool → Option (Nat × List Bool)
  | [] => none
  | false :: rest => some (0, rest)
  | true :: rest =>
      match unaryDecode rest with
      | none => none
      | some (q, rem) => some (q + 1, rem)

/-- Fixed k-bit LSB-first binary encoder for remainder r < 2^k. -/
def fixedEncode : Nat → Nat → List Bool
  | 0, _ => []
  | k + 1, r => (r % 2 == 1) :: fixedEncode k (r / 2)

/-- Streaming fixed k-bit LSB-first binary decoder. -/
def fixedDecode : Nat → List Bool → Option (Nat × List Bool)
  | 0, bits => some (0, bits)
  | _ + 1, [] => none
  | k + 1, b :: rest =>
      match fixedDecode k rest with
      | none => none
      | some (val, rem) => some ((if b then 1 else 0) + 2 * val, rem)

/-- Complete Golomb-Rice bitstream encoder (unary quotient ++ k-bit remainder). -/
def encodeGR (k n : Nat) : List Bool :=
  unaryEncode (n / 2 ^ k) ++ fixedEncode k (n % 2 ^ k)

/-- Complete streaming Golomb-Rice bitstream decoder. -/
def decodeGR (k : Nat) (bits : List Bool) : Option (Nat × List Bool) :=
  match unaryDecode bits with
  | none => none
  | some (q, rem1) =>
      match fixedDecode k rem1 with
      | none => none
      | some (r, rem2) => some (q * 2 ^ k + r, rem2)

/-- Gap encoder for strictly increasing indices relative to a running offset `prevPlusOne`.
    For first element use `prevPlusOne = 0`; afterwards `prevPlusOne = c_{i-1} + 1`. -/
def encodeGapsFrom : Nat → List Nat → List Nat
  | _, [] => []
  | offset, c :: cs => (c - offset) :: encodeGapsFrom (c + 1) cs

/-- Streaming gap decoder reconstructing strictly increasing indices from gaps. -/
def decodeGapsFrom : Nat → List Nat → List Nat
  | _, [] => []
  | offset, d :: ds => (offset + d) :: decodeGapsFrom (offset + d + 1) ds

/-- Predicate asserting every index in `cs` is strictly increasing and >= `offset`. -/
def strictlyIncreasingFrom : Nat → List Nat → Prop
  | _, [] => True
  | offset, c :: cs => offset ≤ c ∧ strictlyIncreasingFrom (c + 1) cs

-- Helper lemmas
private theorem unaryEncode_length (q : Nat) : (unaryEncode q).length = q + 1 := by
  induction q with
  | zero => rfl
  | succ m ih =>
      unfold unaryEncode
      simp [ih]

private theorem fixedEncode_length (k r : Nat) : (fixedEncode k r).length = k := by
  induction k generalizing r with
  | zero => rfl
  | succ m ih =>
      unfold fixedEncode
      simp [ih]

/-- Theorem 1: Exact Golomb-Rice Quotient-Remainder Bijection (q * 2^k + r = n with r < 2^k). -/
theorem golomb_rice_qr_bijection (k n : Nat) :
    (n / 2 ^ k) * 2 ^ k + n % 2 ^ k = n ∧ n % 2 ^ k < 2 ^ k := by
  have hpos : 0 < 2 ^ k := Nat.pow_pos (by omega)
  constructor
  · rw [Nat.mul_comm]
    exact Nat.div_add_mod n (2 ^ k)
  · exact Nat.mod_lt n hpos

/-- Theorem 2: Uniqueness of the Golomb-Rice (q, r) Representation. -/
theorem golomb_rice_qr_unique (k q1 r1 q2 r2 : Nat)
    (hr1 : r1 < 2 ^ k) (hr2 : r2 < 2 ^ k)
    (heq : q1 * 2 ^ k + r1 = q2 * 2 ^ k + r2) :
    q1 = q2 ∧ r1 = r2 := by
  have hpos : 0 < 2 ^ k := Nat.pow_pos (by omega)
  have hd1 : (q1 * 2 ^ k + r1) / 2 ^ k = q1 := by
    rw [Nat.mul_comm, Nat.mul_add_div hpos, Nat.div_eq_of_lt hr1, Nat.add_zero]
  have hd2 : (q2 * 2 ^ k + r2) / 2 ^ k = q2 := by
    rw [Nat.mul_comm, Nat.mul_add_div hpos, Nat.div_eq_of_lt hr2, Nat.add_zero]
  have hq : q1 = q2 := by rw [← hd1, heq, hd2]
  subst hq
  exact ⟨rfl, by omega⟩

/-- Theorem 3: Exact Streaming Unary Quotient Encode/Decode Round-Trip. -/
theorem unary_encode_decode_roundtrip (q : Nat) (rest : List Bool) :
    unaryDecode (unaryEncode q ++ rest) = some (q, rest) := by
  induction q with
  | zero => rfl
  | succ m ih =>
      unfold unaryEncode
      simp only [List.cons_append, unaryDecode, ih]

/-- Theorem 4: Prefix-Free Property of Unary Quotient Codes.
    If unaryEncode q1 ++ s1 = unaryEncode q2 ++ s2, then q1 = q2 and s1 = s2. -/
theorem unary_prefix_free (q1 q2 : Nat) (s1 s2 : List Bool)
    (h : unaryEncode q1 ++ s1 = unaryEncode q2 ++ s2) :
    q1 = q2 ∧ s1 = s2 := by
  have hd := congrArg unaryDecode h
  rw [unary_encode_decode_roundtrip, unary_encode_decode_roundtrip] at hd
  injection hd with hpair
  injection hpair with hq hs
  exact ⟨hq, hs⟩

/-- Theorem 5: Exact Streaming k-Bit Fixed Remainder Encode/Decode Round-Trip. -/
theorem fixed_bits_roundtrip (k : Nat) :
    ∀ (r : Nat) (rest : List Bool), r < 2 ^ k →
      fixedDecode k (fixedEncode k r ++ rest) = some (r, rest) := by
  induction k with
  | zero =>
      intro r rest hr
      have hr0 : r = 0 := by
        simp only [Nat.pow_zero] at hr
        omega
      subst hr0
      rfl
  | succ m ih =>
      intro r rest hr
      have hhalf : r / 2 < 2 ^ m := by
        rw [Nat.pow_succ] at hr
        omega
      unfold fixedEncode
      simp only [List.cons_append, fixedDecode, ih (r / 2) rest hhalf]
      have hbit : (if (r % 2 == 1) then 1 else 0) + 2 * (r / 2) = r := by
        have hmod : r % 2 = 0 ∨ r % 2 = 1 := by omega
        rcases hmod with h0 | h1
        · simp [h0]; omega
        · simp [h1]; omega
      rw [hbit]

/-- Theorem 6: Full Bit-Exact Lossless Streaming Golomb-Rice Round-Trip. -/
theorem golomb_rice_bitstream_roundtrip (k n : Nat) (rest : List Bool) :
    decodeGR k (encodeGR k n ++ rest) = some (n, rest) := by
  unfold decodeGR encodeGR
  rw [List.append_assoc, unary_encode_decode_roundtrip]
  dsimp only
  have hbij := golomb_rice_qr_bijection k n
  rw [fixed_bits_roundtrip k (n % 2 ^ k) rest hbij.2]
  dsimp only
  rw [hbij.1]

/-- Theorem 7: Exact Golomb-Rice Bit-Length Formula: (n / 2^k) + 1 + k. -/
theorem golomb_rice_exact_bit_length (k n : Nat) :
    (encodeGR k n).length = grBitLen k n := by
  unfold encodeGR grBitLen
  rw [List.length_append, unaryEncode_length, fixedEncode_length]

/-- Theorem 8: Strict Bit-Length Dominance Over INT32 for Small Gaps.
    Whenever k < 31 and n < (31 - k) * 2^k, Golomb-Rice uses strictly fewer than 32 bits. -/
theorem golomb_rice_strict_int32_bound (k n : Nat)
    (hk : k < 31) (hgap : n < (31 - k) * 2 ^ k) :
    grBitLen k n < 32 := by
  unfold grBitLen
  have hpos : 0 < 2 ^ k := Nat.pow_pos (by omega)
  have hdiv : n / 2 ^ k < 31 - k := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hgap)
  omega

/-- Theorem 9: 4x Compression Guarantee vs INT32 (<= 8 bits/index).
    Whenever k <= 7 and n < (8 - k) * 2^k, Golomb-Rice uses at most 8 bits (>= 4x smaller than 32). -/
theorem golomb_rice_int32_compression_4x (k n : Nat)
    (hk : k ≤ 7) (hgap : n < (8 - k) * 2 ^ k) :
    grBitLen k n ≤ 8 := by
  unfold grBitLen
  have hdiv : n / 2 ^ k < 8 - k := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hgap)
  omega

/-- Theorem 10: Exact Lossless Gap Transform Bijection on Strictly Increasing Indices. -/
theorem gap_encode_decode_roundtrip (cs : List Nat) :
    ∀ (offset : Nat), strictlyIncreasingFrom offset cs →
      decodeGapsFrom offset (encodeGapsFrom offset cs) = cs := by
  induction cs with
  | nil =>
      intro _ _
      rfl
  | cons c rest ih =>
      intro offset hinc
      rcases hinc with ⟨hle, hrest⟩
      unfold encodeGapsFrom decodeGapsFrom
      have hadd : offset + (c - offset) = c := Nat.add_sub_cancel' hle
      rw [hadd, ih (c + 1) hrest]

/-- Theorem 11: Pure-Unary Specialization at k = 0 (Optimal for 50% Sparsity). -/
theorem golomb_rice_k0_is_unary (n : Nat) :
    grBitLen 0 n = n + 1 := by
  unfold grBitLen
  simp

/-- Theorem 12: Monotonicity of Golomb-Rice Bit Length in Gap Size. -/
theorem golomb_rice_monotone_in_gap (k n1 n2 : Nat) (hle : n1 ≤ n2) :
    grBitLen k n1 ≤ grBitLen k n2 := by
  unfold grBitLen
  have hdiv : n1 / 2 ^ k ≤ n2 / 2 ^ k := Nat.div_le_div_right hle
  omega

end GolombRiceSparseIndex
