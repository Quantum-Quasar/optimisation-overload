# Falsification Graveyard — `ConfGPU-BounceOpt`

Documented naive Confidential Computing (H100 CC / Intel TDX) serving designs tested and rejected due to structural PCIe encryption serialization, buffer contention, or attestation bottlenecks.

---

## 1. `[NOT PROMISING]` Naive Synchronous Bounce-Buffer CC (`naive_sync_cc`)
- **Design:** Default synchronous H2D/D2H transfers through the SWIOTLB bounce buffer + AES-256-GCM encryption serialized with HBM3 compute (`T_step = T_comp + T_io_cc`).
- **Theoretical Failure:** Because `T_io_cc` grows linearly with batch size ($c_{\text{io}} B$) alongside compute ($c_{\text{comp}} B$), synchronous serialization suffers an irreducible asymptotic overhead floor of $c_{\text{io}} / c_{\text{comp}} \approx 34.7\%$ regardless of batch size (`sync_bounce_buffer_strict_overhead`, `double_buffer_dominates_sync`).
- **Observed Quantitative Failure (`sim.py`, `B = 1..128`):**
  - Overhead starts at **`+146.51%`** at `B = 1` and never drops below `5%` (`B* = None`).
  - Even at `B = 64` and `B = 128`, overhead remains stuck at **`+39.65%`** and **`+37.21%`** (vs `+0.37%` and `+0.28%` for `ConfGPU-BounceOpt`).
- **Breaks at:** All batch sizes; loses `>28%` serving throughput at `B = 64`.

## 2. `[NOT PROMISING]` Frequent / Per-Request Re-Attestation (`frequent_reattest_cc`)
- **Design:** Re-run the full SPDM + H100 CC + Intel TDX remote attestation quote handshake (`28.0 ms`) every 5 batches instead of establishing a long-lived session key amortized over `K >= 10,000` batches.
- **Theoretical Failure:** Violates `attestation_amortization_bound` (`M * T_att < K * T_step`) and triggers `frequent_reattestation_exceeds_2x` whenever `T_att > T_step`.
- **Observed Quantitative Failure (`sim.py`):**
  - Mean overhead explodes to **`+946.5%`** at `B = 1`, **`+183.1%`** at `B = 16`, **`+75.0%`** at `B = 64`, and **`+55.2%`** at `B = 128`.
  - P99 tail latency jumps by `+28 ms` on every attestation boundary, breaking interactive SLOs.
- **Breaks at:** Any re-attestation cadence with `K < 500` batches.

## 3. `[NOT PROMISING]` Single-Buffer Async DMA Without Ping-Pong Ring (`single_buffer_async_cc`)
- **Design:** Use an asynchronous CUDA stream with only a **single** pinned SWIOTLB bounce buffer shared between H2D and D2H transfers.
- **Theoretical Failure:** Because batch $i+1$'s H2D AES-GCM encryption cannot overwrite the bounce buffer until batch $i$'s D2H transfer and stream fence complete, ~65% of encrypted PCIe latency remains serialized on the critical path.
- **Observed Quantitative Failure (`sim.py`):**
  - Overhead stalls at **`+99.87%`** (`B = 1`), **`+25.98%`** (`B = 64`), and **`+24.29%`** (`B = 128`) — failing the `<5%` target at every batch size.
- **Breaks at:** Any workload where bounce-buffer reuse stalls the copy stream; requires a 2-slot ping-pong ring (double buffering) to unlock full `max(T_comp, T_io_cc)` overlap.

## 4. `[NOT PROMISING]` Batch-1 Serving Without Request Coalescing (`B < B*`)
- **Design:** Deploy double-buffered `ConfGPU-BounceOpt` at `B = 1` or `B = 2` without micro-batching / continuous batching.
- **Theoretical Failure:** Violates `compute_bound_hiding_crossover` (`tau_0 <= (c_comp - c_io) * B`): fixed AES-GCM setup + SWIOTLB sync (`0.95 ms`) exceeds HBM3 compute (`0.69 ms` at `B = 1`), leaving the pipeline strictly PCIe-encryption-bound even with perfect async overlap.
- **Observed Quantitative Failure (`sim.py`):**
  - `ConfGPU-BounceOpt` overhead is **`+53.43%`** at `B = 1` and **`+23.25%`** at `B = 2`, before collapsing to **`+2.41%`** once `B >= B* = 4`.
- **Breaks at:** `B < 4` on the modeled H100 CC profile.
