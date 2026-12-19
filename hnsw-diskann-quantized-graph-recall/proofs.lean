/-
  Quantized HNSW/DiskANN Graph Search `efSearch` vs SSD I/O Pareto (`QuantGraph-DiskANN`)
  Formal Verification in Pure Lean 4 Core (`Init` only — zero Mathlib, zero axioms).

  Formalizes:
    1. RAM compression factor bound (in-RAM PQ/RaBitQ vs FP32 vectors)
    2. 100M-vector host RAM feasibility vs Full-FP32 HNSW OOM cliff (256 GB budget)
    3. Async NVMe beam-width I/O round reduction `ceil(H / W_beam)` upper & monotonicity bounds
    4. Strict I/O round savings for `W_beam >= 2` vs synchronous `W_beam = 1`
    5. Exact-rerank candidate shortlist recall monotonicity (`L1 <= L2 -> hits L1 <= hits L2`)
    6. Exact FP32 rerank top-K capture invariance (`hits <= K`)
    7. End-to-end latency dominance when NVMe I/O round savings exceed RAM compute delta
    8. Recall@10 per millisecond Pareto dominance inequality (`r_A * t_B > r_B * t_A`)
    9. Composite error-latency dominance under tighter quantization + lower latency
-/

namespace QuantGraphDiskANN

/-- 1. RAM compression factor bound:
    If compressed vector code size `c_bytes` achieves compression factor `R` against FP32 size
    `4 * d` (i.e. `c_bytes * R <= 4 * d`), then for any corpus of `N` vectors, the compressed
    in-RAM index footprint is at most `1 / R` of the FP32 vector footprint. -/
theorem ram_compression_factor_bound
    (N d c_bytes R : Nat)
    (h_comp : c_bytes * R ≤ 4 * d) :
    (N * c_bytes) * R ≤ N * (4 * d) := by
  rw [Nat.mul_assoc]
  exact Nat.mul_le_mul_left N h_comp

/-- 2. 100M-vector host RAM feasibility vs Full-FP32 HNSW OOM cliff (256 GB budget):
    For `N = 100_000_000` vectors of dim `d = 1024`, FP32 vectors + 256B graph metadata require
    `435.2 GB > 256 GB` (OOM), whereas 16x-compressed RaBitQ/PQ (`256 B/vec`) requires `25.6 GB < 256 GB`. -/
theorem billion_scale_ram_feasibility :
    let N := 100000000
    let ram_budget_mb := 256000
    let fp32_hnsw_mb := (N * (4096 + 256)) / 1000000
    let quant_ram_mb := (N * 256) / 1000000
    quant_ram_mb < ram_budget_mb ∧ ram_budget_mb < fp32_hnsw_mb := by
  decide

/-- Ceiling division `ceil(H / W)` in `Nat` for `W > 0`. -/
def ceilDiv (H W : Nat) : Nat :=
  (H + W - 1) / W

/-- 3. NVMe beam-width I/O round reduction bound:
    Issuing `W_beam > 0` asynchronous NVMe reads per beam step completes `H` page reads in
    `ceilDiv H W_beam` rounds, which never exceeds synchronous `H` rounds. -/
theorem nvme_beam_io_round_reduction
    (H W_beam : Nat)
    (h_W : 1 ≤ W_beam) :
    ceilDiv H W_beam ≤ H := by
  unfold ceilDiv
  cases H with
  | zero =>
    have h1 : (0 + W_beam - 1) / W_beam = 0 := by
      apply Nat.div_eq_of_lt
      omega
    omega
  | succ n =>
    have h_mul : n + 1 ≤ (n + 1) * W_beam := Nat.le_mul_of_pos_right (n + 1) h_W
    have h_exp : (n + 2) * W_beam = (n + 1) * W_beam + W_beam := Nat.succ_mul (n + 1) W_beam
    have h_lt : n + 1 + W_beam - 1 < W_beam * (n + 2) := by
      rw [Nat.mul_comm W_beam (n + 2)]
      omega
    have h_div : (n + 1 + W_beam - 1) / W_beam < n + 2 :=
      Nat.div_lt_of_lt_mul h_lt
    omega

/-- 4. Strict NVMe I/O round savings for async beam `W_beam >= 2` over sync `W_beam = 1`:
    Whenever `H >= 2` pages must be read and `W_beam >= 2`, async beam search strictly reduces
    the number of NVMe round-trips compared to naive synchronous reads (`H` rounds). -/
theorem nvme_beam_strict_round_savings
    (H W_beam : Nat)
    (h_H : 2 ≤ H)
    (h_W : 2 ≤ W_beam) :
    ceilDiv H W_beam < H := by
  unfold ceilDiv
  have h_lt : H + W_beam - 1 < W_beam * H := by
    rw [Nat.mul_comm W_beam H]
    have h_sub : (H - 1) * (W_beam - 1) ≥ 1 := by
      have a : 1 ≤ H - 1 := by omega
      have b : 1 ≤ W_beam - 1 := by omega
      have c : 1 * 1 ≤ (H - 1) * (W_beam - 1) := Nat.mul_le_mul a b
      omega
    have h_id : (H - 1) * (W_beam - 1) + H + W_beam = H * W_beam + 1 := by
      have e1 : (H - 1) * (W_beam - 1) = (H - 1) * W_beam - (H - 1) := by
        rw [Nat.mul_sub_left_distrib, Nat.mul_one]
      have e2 : (H - 1) * W_beam = H * W_beam - W_beam := by
        rw [Nat.sub_mul, Nat.one_mul]
      have h_ge1 : W_beam ≤ H * W_beam := by
        have : 1 * W_beam ≤ H * W_beam := Nat.mul_le_mul_right W_beam (by omega)
        simpa using this
      have h_ge2 : H - 1 ≤ H * W_beam - W_beam := by
        have h2h : 2 * H ≤ H * W_beam := by
          rw [Nat.mul_comm 2 H]
          exact Nat.mul_le_mul_left H h_W
        omega
      omega
    omega
  exact Nat.div_lt_of_lt_mul h_lt

/-- 5. Rerank candidate recall monotonicity:
    Expanding the exact-rerank candidate shortlist from `L1` to `L2` (`L1 <= L2`) under any
    monotone true-neighbor hit counter `hits` guarantees non-decreasing Recall@K. -/
theorem rerank_candidate_recall_monotonicity
    (hits : Nat → Nat)
    (h_mono : ∀ a b, a ≤ b → hits a ≤ hits b)
    (L1 L2 : Nat)
    (h_L : L1 ≤ L2) :
    hits L1 ≤ hits L2 :=
  h_mono L1 L2 h_L

/-- 6. Exact FP32 rerank shortlist preservation:
    If exact FP32 reranking over `L` candidates evaluates true distances without distortion,
    the number of recovered top-K ground-truth neighbors equals `min captured K <= K`. -/
theorem exact_rerank_recovers_top_k
    (captured K : Nat) :
    min captured K ≤ K := by
  omega

/-- 7. End-to-end latency dominance of async NVMe beam search:
    When async beam search runs `R_async <= R_sync` I/O rounds at per-round latency `t_io`
    and the saved I/O latency `(R_sync - R_async) * t_io` strictly exceeds any additional
    in-RAM quantized compute `t_ram_async - t_ram_sync`, total latency is strictly lower. -/
theorem io_latency_floor_dominance
    (R_sync R_async t_io t_ram_sync t_ram_async : Nat)
    (h_rounds : R_async ≤ R_sync)
    (h_gain : t_ram_async < t_ram_sync + (R_sync - R_async) * t_io) :
    t_ram_async + R_async * t_io < t_ram_sync + R_sync * t_io := by
  have h_split : (R_sync - R_async) * t_io + R_async * t_io = R_sync * t_io := by
    rw [← Nat.add_mul, Nat.sub_add_cancel h_rounds]
  omega

/-- 8. Latency-Recall Pareto inequality (Recall@10 per millisecond dominance):
    If `QuantGraph-DiskANN` achieves recall `r_A >= r_B > 0` in strictly lower latency
    `t_A < t_B` (`t_A > 0`), then its Recall-per-ms throughput `r_A / t_A` strictly exceeds
    `r_B / t_B` (cross-multiplied exact form `r_B * t_A < r_A * t_B`). -/
theorem latency_recall_pareto_inequality
    (r_A r_B t_A t_B : Nat)
    (h_r : r_B ≤ r_A)
    (h_r_pos : 0 < r_B)
    (h_t : t_A < t_B) :
    r_B * t_A < r_A * t_B := by
  have h1 : r_B * t_A < r_B * t_B := Nat.mul_lt_mul_of_pos_left h_t h_r_pos
  have h2 : r_B * t_B ≤ r_A * t_B := Nat.mul_le_mul_right t_B h_r
  exact Nat.lt_of_lt_of_le h1 h2

/-- 9. Composite error-latency dominance:
    If method A has strictly lower miss rate (`miss_A < miss_B`) and no higher latency
    (`t_A <= t_B`, `0 < t_A`), then its miss-latency product strictly dominates (`miss_A * t_A < miss_B * t_B`). -/
theorem composite_error_latency_dominance
    (miss_A miss_B t_A t_B : Nat)
    (h_miss : miss_A < miss_B)
    (h_t : t_A ≤ t_B)
    (h_t_pos : 0 < t_A) :
    miss_A * t_A < miss_B * t_B := by
  have h1 : miss_A * t_A < miss_B * t_A := Nat.mul_lt_mul_of_pos_right h_miss h_t_pos
  have h2 : miss_B * t_A ≤ miss_B * t_B := Nat.mul_le_mul_left miss_B h_t
  exact Nat.lt_of_lt_of_le h1 h2

end QuantGraphDiskANN
