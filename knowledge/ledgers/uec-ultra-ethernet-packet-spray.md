# Ledger: UEC Per-Packet Spraying, Out-of-Order RDMA Completion & PFC-Free Congestion Control
- **Directory:** `uec-ultra-ethernet-packet-spray/`
- **Audit Section(s):** `Wave 43 — UEC Per-Packet Spraying, Out-of-Order RDMA Completion & PFC-Free Congestion Control (100K-GPU Fabric)`
- **Verification Contract:** `python3 uec-ultra-ethernet-packet-spray/verify.py` (`PASS`)
- **Last Updated:** Wave 43 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`UEC-Spray-Bitmap-OoO`** (Capacity-Weighted Per-Packet Spraying + Lock-Free OoO Bitmap + Direct-to-HBM Scatter) | `[PROMISING]` | **`56.706 us`** p99 FCT (**`9.09x`** faster than F1), **`0.9852`** bisection util (**`6.17x`** higher than F1), **`0`** bit mismatches across 256-pkt OoO permutations | **Yes** (bit-exact direct scatter + semilattice bitmap; 10 Lean 4 theorems) | Breaks if >50% of spine links blackhole simultaneously within <1 RTT before EWMA weights converge |
| **`UEC-NSCC-Trim-Pacer`** (PFC-Free RTT-Gradient + ECN + 64B Packet Trimming Selective-NACK) | `[PROMISING]` | **`700.996 us`** 64:1 incast p99 FCT (**`2.33x`** faster than F2), **`0.00599`** rtx ratio (**`32.38x`** lower than F2), **`0.0 us`** victim stall (vs `514.02 us` PFC) | **Yes** (exact selective packet recovery) | Requires switch packet-trimming hardware; degrades under >10% sustained physical link bit errors |
| **`Static-ECMP-Hash-5Tuple`** (F1) | `[NOT PROMISING]` | `515.316 us` p99 FCT (`9.09x` slower) and `0.1598` bisection utilization | Yes (slow) | Elephant-flow hash collisions + pinning onto 25%-capacity degraded links (`spray_load_balance_beats_ecmp_collision`) |
| **`RoCEv2-PFC-GoBackN`** (F2) | `[NOT PROMISING]` | `1636.59 us` p99 FCT (`2.33x` slower), `0.19393` rtx ratio (`32.38x` worse), `514.02 us` victim-flow stall | Yes (HoL stalls) | 64:1 incast triggers Go-Back-N full-window replays and upstream PFC pause storms (`selective_retransmit_beats_gobackn`) |

## Reusable Verified Primitives (For Other Problems)
- **`simulate_ooo_bitmap_assembly` (`uec-ultra-ethernet-packet-spray/simulator.py`)**: Lock-free 64-bit/256-bit sliding-window completion bitmap with idempotent direct-to-HBM scatter writes (zero reorder buffer stalls).
- **`ooo_bitmap_or_assoc_comm` & `spray_load_balance_beats_ecmp_collision` (`uec-ultra-ethernet-packet-spray/proofs.lean`)**: Machine-checked Lean 4.36.0 proofs of out-of-order completion invariance and per-packet spray dominance over ECMP hash collisions.
- **`selective_retransmit_beats_gobackn` & `packet_trimming_reduces_queue_occupancy` (`uec-ultra-ethernet-packet-spray/proofs.lean`)**: Machine-checked certificates for 64x congested buffer reduction via 64B packet trimming and selective NACK dominance over Go-Back-N.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Flow-level 5-tuple ECMP hashing (`Static-ECMP-Hash-5Tuple`) across 64 spine paths on 100K-GPU MoE All-to-All bursts.
  - **`breaks_at`:** `num_flows = 64` elephant flows (4 MB each) with `4/64` degraded uplinks (25% capacity); hash collisions + degraded-path pinning cut bisection utilization to `0.1598` and inflate p99 FCT to `515.316 us` (`9.09x` worse).
  - **`salvage`:** 5-tuple hashing remains useful only for tiny `<64 KB` control messages where packet spraying header overhead is unnecessary.
  - **`closeness`:** Viable only when flow count exceeds `100x` path count with uniform tiny flows and zero degraded links.
- **`kind`:** `regime_inversion`
  - **`strategy`:** Lossless RoCEv2 with PFC pause frames and Go-Back-N retransmission (`RoCEv2-PFC-GoBackN`) under 64:1 incast.
  - **`breaks_at`:** `64:1` incast with `1.5%` drop/reorder rate across 256-packet BDP windows; Go-Back-N spikes retransmit ratio to `0.19393` (`32.38x` worse) and PFC pause spreading stalls innocent victim flows by `514.02 us`, inflating p99 FCT to `1636.59 us`.
  - **`salvage`:** ECN marking thresholds from RoCEv2 DCQCN remain directly reusable as the proactive rate-control signal inside `UEC-NSCC-Trim-Pacer`.
  - **`closeness`:** Works only on small `<32`-node single-ToR fabrics with strict in-order routing and `<4:1` incast fan-in.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `UEC-Spray-Bitmap-OoO` with `smartnic-dpu-collective-offload/` to run EWMA path-weight updates inside BlueField-4 DPU hardware.
- [ ] Extend `UEC-NSCC-Trim-Pacer` to multi-tenant QoS isolation across mixed training and disaggregated prefill/decode KV-transfer traffic.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 43 (UEC Per-Packet Spraying & PFC-Free Congestion Control):** `[Empirical Note — Promising]` `UEC-Spray-Bitmap-OoO` + `UEC-NSCC-Trim-Pacer` delivers `56.706 us` p99 FCT (`9.09x` faster, `0.9852` bisection util) with `0` bit mismatches on out-of-order HBM scatter assembly, and `700.996 us` 64:1 incast p99 (`2.33x` faster, `32.38x` lower rtx, `0.0 us` victim stall; 10 Lean 4 theorems verified). `[Empirical Note — Not Promising]` Static 5-tuple ECMP collapses to `0.1598` util under degraded links, and RoCEv2 PFC + Go-Back-N suffers `514.02 us` victim-flow HoL stalls and `19.4%` retransmit overhead under 64:1 incast.
