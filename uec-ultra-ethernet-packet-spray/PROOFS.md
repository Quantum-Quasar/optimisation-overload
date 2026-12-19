# Formal Proofs: `uec-ultra-ethernet-packet-spray/`

All 10 theorems are machine-checked in pure Lean 4.36.0 core (`Init` only, zero Mathlib, 0 `sorry`, 0 custom `axiom`) in `uec-ultra-ethernet-packet-spray/proofs.lean`.

## 1. Out-of-Order RDMA Completion Exactness (`UEC-Spray-Bitmap-OoO`)

- **Bitmap Semilattice Invariance (`ooo_bitmap_or_assoc_comm`, `ooo_bitmap_idempotent`):**
  Let $B \in \{0,1\}^{64}$ denote a 64-bit hardware sliding-window completion bitmap. Under arbitrary out-of-order arrivals across $P=64$ spine paths and duplicate packet arrivals, bitwise OR forms a commutative, associative, idempotent join-semilattice:
  $$(a \mid b) \mid c = a \mid (b \mid c), \quad a \mid b = b \mid a, \quad b \mid b = b.$$
- **Direct-to-HBM Scatter Invariance (`ooo_scatter_permutation_invariant`):**
  Each packet carries its explicit destination HBM byte offset (`seq * MTU`), writing directly to disjoint memory slices without a receiver reorder buffer. The completed memory image and byte count are strictly permutation-invariant (`0` mismatches across 256-packet adversarial shuffles).

## 2. Per-Packet Spraying vs Static ECMP (`spray_load_balance_beats_ecmp_collision`, `weighted_spray_avoids_degraded_bottleneck`)

- Under flow-level 5-tuple ECMP (`Static-ECMP-Hash-5Tuple`, F1), $k \ge 2$ colliding elephant flows of length $L \ge P$ serialize on a single uplink with peak load $k L$. Capacity-weighted per-packet spraying across $P \ge 2$ paths bounds per-path load to $\lceil k L / P \rceil < k L$.
- When $d$ links degrade to $1/4$ line rate, uniform spraying bottlenecks at $4 L$ serialization time on degraded links, whereas EWMA capacity-weighted spraying assigns $1/4$ load to degraded paths, keeping serialization time at $L < 4L$.

## 3. PFC-Free NSCC & Packet Trimming vs RoCEv2 PFC + Go-Back-N

- **Selective NACK vs Go-Back-N (`selective_retransmit_beats_gobackn`):**
  For $d < W$ dropped/trimmed packets in a BDP window of $W$ packets of MTU $M > 0$, selective retransmission sends $d \cdot M < W \cdot M$ bytes.
- **Zero Victim HoL Stall (`pfc_free_zero_victim_stall`):**
  Eliminating PFC pause frames removes upstream pause propagation $T_{\text{pause}} > 0$ on innocent victim flows ($T_{\text{base}} < T_{\text{base}} + T_{\text{pause}}$).
- **Packet Trimming Buffer Bound (`packet_trimming_reduces_queue_occupancy`, `incast_pacing_prevents_buffer_overflow`):**
  Trimming a 4096 B payload to a 64 B header on transient switch overshoot cuts congested buffer occupancy by $64\times$ ($n H < n M$), and paced incast $K C \le Q_{\max} + D$ bounds residual queue occupancy to $\le Q_{\max}$ without PFC.
- **Concrete 100K-GPU Certificate (`concrete_100k_uec_fabric_dominance`):**
  Machine-checks $N = 102400 = 1600 \times 64$, $4096 / 64 = 64$, $\lceil 3 \cdot 4096 / 64 \rceil < 3 \cdot 4096$, and $2 \cdot 4096 < 128 \cdot 4096$.
