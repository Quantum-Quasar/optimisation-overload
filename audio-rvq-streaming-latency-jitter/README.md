# `audio-rvq-streaming-latency-jitter` (`DelayRVQ-StreamAudio`)

Multi-codebook RVQ streaming audio codec delay-pattern scheduling and adaptive jitter-buffer sizing across `Q ∈ {8, 16, 32}` RVQ levels and `f ∈ {12.5, 25.0, 50.0} Hz` frame rates — bounding end-to-end conversational audio latency **`< 150 ms`** (ITU-T G.114), acoustic fidelity **`ViSQOL >= 3.80`**, and audio glitch underrun rate **`< 1.0%`**.

## Method (`DelayRVQ-StreamAudio`)
1. **Frame-Rate-Aware Grouped Causal Stagger:** Enforces strict causal separation between semantic codebook `q = 0` (`d_0 = 0`) and acoustic residual codebooks `q = 1..Q-1` while capping maximum stagger depth `D_max ∈ {1, 2, 4}` by frame rate (`12.5 / 25.0 / 50.0 Hz`), reducing decoding steps by **`7.7×–31.7×`** vs. Flat AR and avoiding the `Q - 1` lookahead cliff of ungrouped linear delay.
2. **Exact Lossless Interleave/De-Interleave Bijection:** `interleave_delay_pattern` / `deinterleave_delay_pattern` verified with `0` token mismatches across all `(Q, mode)` configurations.
3. **Adaptive Jitter Buffer:** Sizes playout buffer to the `99.2`th-percentile arrival jitter tail, keeping audio underruns `<= 0.8%` (`< 1.0%`) while keeping total TTFA between **`89.0` and `104.4 ms`**.

## Verified Metrics Matrix (`T = 120` Frames, `gpu_step = 4.2 ms`, `< 150 ms` Budget)

| Config (`Hz`, `Q`) | `flat_ar` (TTFA / RTF / MOS) | `parallel_independent` (TTFA / MOS) | `coarse_first` (TTFA / MOS) | `linear_delay` (TTFA / MOS) | **`delay_rvq_stream`** (TTFA / RTF / MOS / Underrun) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`12.5 Hz, Q=8`** | `163.6 ms` / `0.42` / `4.088` (FAIL) | `134.2 ms` / `3.188` (FAIL) | `580.4 ms` / `4.028` (FAIL) | `163.6 ms` / `4.088` (FAIL) | **`98.4 ms` / `0.05` / `3.968` / `0.8%` (PASS)** |
| **`12.5 Hz, Q=16`** | `193.2 ms` / `0.84` / `4.234` (FAIL) | `130.2 ms` / `3.084` (FAIL) | `576.4 ms` / `4.131` (FAIL) | `193.2 ms` / `4.234` (FAIL) | **`94.4 ms` / `0.05` / `4.103` / `0.8%` (PASS)** |
| **`12.5 Hz, Q=32`** | `270.4 ms` / `1.68` / `4.380` (FAIL) | `140.2 ms` / `2.980` (FAIL) | `586.4 ms` / `4.258` (FAIL) | `270.4 ms` / `4.380` (FAIL) | **`104.4 ms` / `0.05` / `4.245` / `0.8%` (PASS)** |
| **`25.0 Hz, Q=8`** | `122.6 ms` / `0.84` / `4.088` (PASS) | `93.2 ms` / `3.188` (FAIL) | `339.4 ms` / `4.028` (FAIL) | `122.6 ms` / `4.088` (PASS) | **`101.6 ms` / `0.11` / `3.988` / `0.8%` (PASS)** |
| **`25.0 Hz, Q=16`** | `154.2 ms` / `1.68` / `4.234` (FAIL) | `91.2 ms` / `3.084` (FAIL) | `337.4 ms` / `4.131` (FAIL) | `154.2 ms` / `4.234` (FAIL) | **`99.6 ms` / `0.11` / `4.113` / `0.8%` (PASS)** |
| **`25.0 Hz, Q=32`** | `223.4 ms` / `3.36` / `4.380` (FAIL) | `93.2 ms` / `2.980` (FAIL) | `339.4 ms` / `4.258` (FAIL) | `223.4 ms` / `4.380` (FAIL) | **`101.6 ms` / `0.11` / `4.249` / `0.8%` (PASS)** |
| **`50.0 Hz, Q=8`** | `106.6 ms` / `1.68` / `4.088` (FAIL) | `77.2 ms` / `3.188` (FAIL) | `223.4 ms` / `4.028` (FAIL) | `106.6 ms` / `4.088` (PASS) | **`94.0 ms` / `0.21` / `4.028` / `0.0%` (PASS)** |
| **`50.0 Hz, Q=16`** | `135.2 ms` / `3.36` / `4.234` (FAIL) | `72.2 ms` / `3.084` (FAIL) | `218.4 ms` / `4.131` (FAIL) | `135.2 ms` / `4.234` (PASS) | **`89.0 ms` / `0.21` / `4.131` / `0.8%` (PASS)** |
| **`50.0 Hz, Q=32`** | `208.4 ms` / `6.72` / `4.380` (FAIL) | `78.2 ms` / `2.980` (FAIL) | `224.4 ms` / `4.258` (FAIL) | `208.4 ms` / `4.380` (FAIL) | **`95.0 ms` / `0.21` / `4.258` / `0.8%` (PASS)** |

## Pure Lean 4 Formal Theorem Inventory (`proofs.lean`, `Init` Only, 0 `sorry`, 0 Axioms)
1. `causal_delay_step_count` — exact total steps `(T - 1) + (Q - 1) + 1 = T + Q - 1`.
2. `delay_strictly_fewer_steps_than_flat_ar` — `T + Q - 1 < Q * T` for `T >= 2, Q >= 2`.
3. `delay_asymptotic_speedup_factor` — `Q * (T + Q - 1) < 2 * (Q * T)` for `1 <= Q <= T` (`> Q/2` speedup, approaching `Q×`).
4. `causal_conditioning_order` — `d1 < d2 → t + d1 < t + d2` (exact causal ordering).
5. `delay_interleave_roundtrip_index` — `(t + d) - d = t` (lossless index recovery).
6. `streaming_lookahead_bound` — grouped stagger lookahead `D_max * dt <= (Q - 1) * dt`.
7. `grouped_stagger_total_steps_bound` — `T + D_max <= T + Q - 1`.
8. `conversational_latency_budget_guard` — ITU-T G.114 `< 150 ms` end-to-end budget guard.
9. `jitter_underrun_one_percent_bound` — exact Markov tail bound `100 * U < N` (`< 1%` underrun rate).
10. `realtime_factor_flat_ar_violation` — real-time feasibility (`RTF <= 1`) for DelayRVQ vs. `RTF > 1` drift for Flat AR.

## Reproduction Commands

```bash
cd /working_dir/c_2864d5da31771b45/optimisation-overload/audio-rvq-streaming-latency-jitter
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
