# `ConfGPU-BounceOpt`: Confidential GPU (H100 CC / TDX) PCIe Bounce-Buffer Encryption & Batch Amortization

Models and formally verifies NVIDIA H100 Confidential Computing (`CC-On`) + Intel TDX PCIe Gen5 AES-256-GCM bounce-buffer encryption overhead, double-buffered async DMA pipelining, and the exact batch-size amortization crossover $B^*$ where Confidential Computing overhead drops below **5%** (and below **0.5%** at high batch sizes) relative to unencrypted serving.

## Architecture & Mechanism
- **Zero-Overhead Interior HBM3 Compute:** Inside H100 HBM3, hardware memory firewalls protect weights and activations without inline HBM encryption (`hbm_compute_cc == hbm_compute_plain`).
- **Double-Buffered Ping-Pong DMA Streams:** Splits pinned SWIOTLB/AES-GCM bounce buffers into two alternating rings (`copy_stream` + `compute_stream`), replacing serialized `T_comp + T_io_cc` latency with steady-state `max(T_comp, T_io_cc) + T_sync`.
- **Session-Key Attestation Amortization:** Performs the `28 ms` SPDM + H100 CC + TDX quote handshake once per session (`K >= 10,000` batches) instead of per-request.

## Machine-Checked Lean 4 Theorem Inventory (`proofs.lean`, Pure `Init` Only)
10 theorems verified with `/home/spark/.elan/bin/lean proofs.lean` (0 `Mathlib`, 0 `sorry`, 0 custom `axiom`):
1. `interior_hbm_compute_invariance` — Interior HBM3 compute overhead is identically `0`.
2. `sync_bounce_buffer_strict_overhead` — Synchronous bounce-buffer CC strictly increases latency whenever `t_io_plain < t_io_cc`.
3. `double_buffer_hiding_condition` — When `t_io_cc ≤ t_comp`, double-buffering hides 100% of PCIe encryption (`max t_comp t_io_cc = t_comp`).
4. `double_buffer_dominates_sync` — Pipelined double-buffering strictly dominates synchronous CC for all positive compute and I/O times.
5. `pcie_overhead_fraction_bound` — Residual overhead is strictly `< 1 / M` (e.g. `< 5%` for `M = 20`) whenever `M * t_overhead < t_base`.
6. `batch_amortization_threshold_b_star` — Exact batch threshold $B^*$ guaranteeing $\le 1/M$ overhead for all $B \ge B^*$.
7. `compute_bound_hiding_crossover` — When `c_io ≤ c_comp` and `tau_0 ≤ (c_comp - c_io) * B`, encrypted PCIe transfer is completely hidden behind HBM compute.
8. `overhead_fraction_strict_decreasing` — Relative overhead strictly decreases as batch compute grows.
9. `attestation_amortization_bound` — Amortizing attestation `T_att` over `K` batches keeps overhead `< 1 / M` when `M * T_att < K * T_step`.
10. `frequent_reattestation_exceeds_2x` — Per-batch re-attestation with `T_att > T_step` strictly exceeds `2×` latency (`>100%` overhead).

## Verified Empirical Metrics (`sim.py`, 200-Batch Trace)
- **Analytical & Empirical `< 5%` Crossover:** `B*_theo = 4`, empirical `ConfGPU-BounceOpt B* = 4` (`+2.41%` overhead), `< 2%` at `B = 8` (`+1.51%`); `Naive Sync CC B* = None` (never reaches `< 5%`).

| Batch (`B`) | Unencrypted (ms) | `ConfGPU-BounceOpt` (ms / ovh%) | `Naive Sync CC` (ms / ovh%) | `Freq Re-Attest` (ms / ovh%) | `Single-Buf Async` (ovh%) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.700 | 1.074 (+53.43%) | 1.725 (+146.51%) | 7.322 (+946.5%) | +99.87% |
| 2 | 0.940 | 1.158 (+23.25%) | 2.048 (+117.96%) | 7.645 (+713.7%) | +80.13% |
| **4 (`B*`)** | **1.419** | **1.454 (+2.41%)** | 2.694 (+89.82%) | 8.291 (+484.2%) | +60.67% |
| 8 | 2.379 | 2.415 (+1.51%) | 3.987 (+67.59%) | 9.584 (+302.9%) | +45.30% |
| 16 | 4.298 | 4.337 (+0.91%) | 6.572 (+52.90%) | 12.169 (+183.1%) | +35.14% |
| 32 | 8.136 | 8.182 (+0.56%) | 11.742 (+44.32%) | 17.339 (+113.1%) | +29.21% |
| 64 | 15.813 | **15.872 (+0.37%)** | 22.082 (+39.65%) | 27.680 (+75.0%) | +25.98% |
| 128 | 31.166 | **31.251 (+0.28%)** | 42.763 (+37.21%) | 48.361 (+55.2%) | +24.29% |

## Reproduction
```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 -m pytest -q
python3 verify.py
```
