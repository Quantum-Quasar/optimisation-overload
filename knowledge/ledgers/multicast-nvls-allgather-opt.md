# Ledger: NVLink Switch (NVLS) Hardware Multicast AllGather & ReduceScatter Optimization
- **Directory:** `multicast-nvls-allgather-opt/`
- **Audit Section(s):** `Wave 35 — NVLink Switch (NVLS) Hardware Multicast Collectives`
- **Verification Contract:** `python3 multicast-nvls-allgather-opt/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `A1: NVLS-Striped-Pipelined-Multicast` | `[PROMISING]` | 2 hops (NVL72) / 4 hops (NVL576); **10.82x** (NVL72 4 MB) & **43.31x** (NVL576 4 MB) faster than Ring; **796.6 GB/s** busbw at 64 MB; `1.00x` HoL factor | Yes (AG `0.0` diff; RS `3.20e-16` relL2) | Requires credit window $W \le C_{\text{mc}}=18$ and symmetric $R=18$ NVLink5 rails |
| `A2: NVLS-Fused-RS-AG-BidirOverlap` | `[PROMISING]` | **1.72x** faster than sequential NVLS RS+AG; **19.73x** (NVL72 4 MB) & **76.52x** (NVL576 4 MB) faster than Ring RS+AG | Yes (same exact AG/RS semantics) | Exploits full-duplex 1800 GB/s NVLink5; requires $K \ge 4$ pipeline chunks |
| `F1: NVLink Ring Collective` | `[NOT PROMISING]` | 71 hops (0.1005 ms) at NVL72, 575 hops (0.7917 ms) at NVL576 on 4 MB (**10.8x–43.3x slower**) | Yes | $O(N)$ startup hops + serial per-hop jitter collapse efficiency at $N \ge 72$ |
| `F2: Unpaced NVLS Multicast Flood` | `[NOT PROMISING]` | **2.05x** HoL stall factor; **2.28x–4.33x** slower mean and **7.29x** worse p99 than A1 at NVL72 4 MB | Yes | $W=72 > C_{\text{mc}}=18$ oversubscribes switch multicast credits by $4\times$ |

## Reusable Verified Primitives (For Other Problems)
- **`Credit-Paced Rail-Striped Multicast Window (W <= C_mc)`**: Guarantees zero NVSwitch multicast credit overflow (`proofs.lean::credit_window_prevents_hol_overflow`) and exact per-rail load balance (`rail_striping_exact_load_balance`). Lives in `multicast-nvls-allgather-opt/simulator.py::simulate_striped_paced_nvls`.
- **`Full-Duplex RS+AG Bidirectional Overlap Bound`**: Proves $T_{\text{fused}} = T + \delta < 2T$ for any pipeline drain $\delta < T$ (`proofs.lean::bidir_overlap_beats_sequential`). Lives in `multicast-nvls-allgather-opt/simulator.py::simulate_fused_rs_ag_bidir`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** Standard NVLink Ring AllGather / ReduceScatter (`F1_Ring_NVLink`) across 72–576 GPUs.
  - **`breaks_at`:** Domain size $N \ge 72$ on tensors $\le 64\text{ MB}$ where $(N-1)\alpha_{\text{hop}}$ exceeds transfer time ($71$ hops at NVL72, $575$ hops at NVL576; $10.82\times$–$43.31\times$ slower than A1).
  - **`salvage`:** Bandwidth optimality $\frac{N-1}{N}$ holds in the asymptotic $M \to \infty$ limit with zero jitter.
  - **`closeness`:** Only competitive for gigabyte-scale tensors ($M \ge 2\text{ GB}$) on jitter-free small domains ($N \le 8$).
- **`kind`:** `hardware_wall`
  - **`strategy`:** Uncoordinated NVLS multicast broadcast flood (`F2_Unpaced_NVLS_Flood`) issuing all $N$ ranks simultaneously without credit pacing or rail striping.
  - **`breaks_at`:** Concurrent multicast writers $W > C_{\text{mc}} = 18$ switch credit slots ($4\times$ oversubscription at $N=72$), triggering $2.05\times$ HoL stall degradation and $7.29\times$ p99 tail inflation.
  - **`salvage`:** Hardware 2-hop multicast latency baseline remains valid once wrapped in credit pacing.
  - **`closeness`:** Revivable only if NVSwitch hardware scales credit slots to $C_{\text{mc}} \ge N$ or software enforces $W \le C_{\text{mc}}$ (which becomes A1).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `NVLS-Fused-RS-AG-BidirOverlap` with FP4/FP8 quantized MoE All-to-All dispatch inside NVL576 domains.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 35 (NVLS Collectives):** `[Empirical Note — Promising]` Rail-striped credit-paced NVLS multicast + full-duplex RS/AG overlap eliminates $O(N)$ ring latency at 72–576 GPUs (10.8x–76.5x speedup, 796.6 GB/s busbw, 9 Lean 4 theorems). `[Empirical Note — Not Promising]` Unpaced NVLS flooding breaks at $W > 18$ credit slots ($2.05\times$ HoL stall).
