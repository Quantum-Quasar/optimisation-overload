/-!
# Formal Proofs: ZeRO-3 All-Gather Prefetch Bucket Sizing vs Peak Fragmentation Memory
Pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero custom axioms).
-/

namespace Zero3PrefetchBucketSizing

/-- Total parameter elements conserved across `nRanks` ZeRO-3 shards. -/
def shardedElements (nRanks shardElems : Nat) : Nat :=
  nRanks * shardElems

/-- Peak transient HBM under a pre-allocated slab-aligned double-buffer ring pool. -/
def ringPoolBytes (bucketBytes : Nat) : Nat :=
  2 * bucketBytes

/-- Peak transient HBM under dynamic unaligned allocation with fragmentation overhead. -/
def dynamicAllocBytes (bucketBytes fragBytes : Nat) : Nat :=
  2 * bucketBytes + fragBytes

/-- Unbucketed per-tensor AllGather latency across `kTensors` tensors in a layer. -/
def perTensorLaunchCost (kTensors alphaUs : Nat) : Nat :=
  kTensors * alphaUs

/-- Bucketed AllGather launch latency (1 collective launch per bucket). -/
def bucketedLaunchCost (alphaUs : Nat) : Nat :=
  alphaUs

/-- Exposed communication latency under async prefetch overlap. -/
def exposedPrefetchLatency (commUs compUs : Nat) : Nat :=
  commUs - compUs

/-- Exposed communication latency without prefetch overlap (synchronous). -/
def syncCommLatency (commUs compUs : Nat) : Nat :=
  commUs + compUs

/-- Slab-aligned byte size (rounds `n` up to a multiple of `slab`). -/
def slabAlign (n slab : Nat) : Nat :=
  if slab = 0 then n else ((n + slab - 1) / slab) * slab

/-- Theorem 1: ZeRO-3 sharding across `nRanks >= 2` strictly reduces per-rank persistent parameter
    memory compared to full replication. -/
theorem zero3_sharding_reduces_persistent_mem (nRanks shardBytes : Nat)
    (hn : 2 ≤ nRanks) (hs : 0 < shardBytes) :
    shardBytes < shardedElements nRanks shardBytes := by
  unfold shardedElements
  have h1 : 1 * shardBytes < nRanks * shardBytes :=
    Nat.mul_lt_mul_of_pos_right (by omega) hs
  simpa using h1

/-- Theorem 2: Pre-allocated ring pool strictly reduces peak transient memory vs dynamic allocation
    whenever caching-allocator fragmentation `fragBytes > 0`. -/
theorem ring_pool_eliminates_fragmentation (bucketBytes fragBytes : Nat)
    (hf : 0 < fragBytes) :
    ringPoolBytes bucketBytes < dynamicAllocBytes bucketBytes fragBytes := by
  unfold ringPoolBytes dynamicAllocBytes
  omega

/-- Theorem 3: Oversized monolithic bucket (`factor >= 2` times optimal bucket) strictly inflates
    ring buffer peak memory. -/
theorem oversized_bucket_inflates_peak_mem (optBucket factor : Nat)
    (hb : 0 < optBucket) (hf : 2 ≤ factor) :
    ringPoolBytes optBucket < ringPoolBytes (factor * optBucket) := by
  unfold ringPoolBytes
  have h1 : 1 * optBucket < factor * optBucket :=
    Nat.mul_lt_mul_of_pos_right (by omega) hb
  omega

/-- Theorem 4: Bucketing `kTensors >= 2` tensors into 1 AllGather strictly reduces collective
    launch overhead compared to unbucketed per-tensor AllGather. -/
theorem bucketing_reduces_launch_overhead (kTensors alphaUs : Nat)
    (hk : 2 ≤ kTensors) (ha : 0 < alphaUs) :
    bucketedLaunchCost alphaUs < perTensorLaunchCost kTensors alphaUs := by
  unfold bucketedLaunchCost perTensorLaunchCost
  have h1 : 1 * alphaUs < kTensors * alphaUs :=
    Nat.mul_lt_mul_of_pos_right (by omega) ha
  simpa using h1

/-- Theorem 5: Exact launch savings from bucketing `kTensors` into 1 AllGather is `(kTensors - 1) * alphaUs`. -/
theorem bucket_launch_savings_exact (kTensors alphaUs : Nat) :
    perTensorLaunchCost kTensors alphaUs - bucketedLaunchCost alphaUs = (kTensors - 1) * alphaUs := by
  unfold perTensorLaunchCost bucketedLaunchCost
  rw [Nat.sub_mul, Nat.one_mul]

/-- Theorem 6: Complete communication hiding — when prefetch AllGather time `commUs <= compUs`,
    exposed prefetch stall is identically zero. -/
theorem prefetch_complete_hiding (commUs compUs : Nat) (h : commUs ≤ compUs) :
    exposedPrefetchLatency commUs compUs = 0 := by
  unfold exposedPrefetchLatency
  omega

/-- Theorem 7: Async prefetch overlap strictly improves step latency over synchronous AllGather
    whenever both compute and communication are positive. -/
theorem async_prefetch_beats_sync (commUs compUs : Nat)
    (hcomm : 0 < commUs) (hcomp : 0 < compUs) :
    compUs + exposedPrefetchLatency commUs compUs < syncCommLatency commUs compUs := by
  unfold exposedPrefetchLatency syncCommLatency
  omega

/-- Theorem 8: Slab alignment never under-allocates (`n <= slabAlign n slab` for `slab > 0`). -/
theorem slab_align_never_underallocates (n slab : Nat) (hs : 0 < slab) :
    n ≤ slabAlign n slab := by
  unfold slabAlign
  have hne : slab ≠ 0 := by omega
  simp [hne]
  have hdiv := Nat.div_add_mod (n + slab - 1) slab
  have hmod : (n + slab - 1) % slab < slab := Nat.mod_lt _ hs
  rw [Nat.mul_comm]
  omega

/-- Theorem 9: Slab-aligned padding waste is strictly less than one slab (`slabAlign n slab < n + slab`). -/
theorem slab_align_waste_bounded (n slab : Nat) (hs : 0 < slab) :
    slabAlign n slab < n + slab := by
  unfold slabAlign
  have hne : slab ≠ 0 := by omega
  simp [hne]
  have hdiv := Nat.div_add_mod (n + slab - 1) slab
  rw [Nat.mul_comm]
  omega

/-- Theorem 10: Total HBM budget feasibility — if persistent shard + double-buffered ring pool +
    activations fit within `hbmCap`, then any smaller bucket also fits. -/
theorem ring_pool_budget_monotone (shardB actB b1 b2 hbmCap : Nat)
    (hle : b1 ≤ b2)
    (hfit : shardB + actB + ringPoolBytes b2 ≤ hbmCap) :
    shardB + actB + ringPoolBytes b1 ≤ hbmCap := by
  unfold ringPoolBytes at *
  omega

end Zero3PrefetchBucketSizing
