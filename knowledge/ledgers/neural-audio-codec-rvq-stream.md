# Ledger: Sub-10ms Causal Streaming RVQ Neural Audio Codec with Delayed-Pattern Parallel Decoding
- **Directory:** `neural-audio-codec-rvq-stream/`
- **Audit Section(s):** `Sec 5.4 / Sec 6.4 (Wave 30 — Sub-10ms Causal Streaming RVQ Neural Audio Codec)`
- **Verification Contract:** `python3 neural-audio-codec-rvq-stream/verify.py` (`PASS`)
- **Last Updated:** Wave 30 / Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`CausalRVQ-DelayedParallel`** | `[PROMISING]` | `9.0 ms` total latency (`<10.0 ms`), `0.0` streaming-vs-offline max abs error (`0` codebook index mismatches), `1` parallel step/frame (`8.0x` fewer serial steps, `RTF = 0.25`), `55.11 dB` SNR (`MSE = 4.672e-7`) at `20.0 kbps` — `+47.80 dB` higher SNR (`60,238x` lower MSE) than `ZeroDelay-Independent-Parallel-RVQ` | Exact streaming parity (`0.0` max err, `1.110e-16` RVQ telescoping; 10 Lean 4.36.0 core theorems) | Requires strictly causal encoder/decoder convolutions (`0` future lookahead) and `d = 1` semantic-acoustic delay (`4.0 ms` hop @ 24 kHz) |
| **`ParetoBitrate-RVQ-Allocator`** | `[PROMISING]` | Reduces average bitrate by `33.75%` (`20.00 -> 13.25 kbps`, `avg_Q = 5.30`) on conversational speech (`45%` pause duty cycle) at identical `9.0 ms` (`<10.0 ms`) latency, `RTF = 0.25`, and `32.14 dB` high-fidelity SNR | Exact bitrate monotonicity & Pareto dominance (Lean Theorems 7, 8, 10) | Bitrate savings scale linearly with silence/low-energy frame fraction; reverts to static `20.0 kbps` on continuous 100%-active music |
| **`NonCausal-Lookahead-Codec`** | `[NOT PROMISING]` | `4`-frame symmetric lookahead pushes total latency to `21.0 ms` (`2.1x` over `10.0 ms` wall); forcibly truncating future taps to `0` lookahead collapses streaming SNR to `8.95 dB` (`-46.16 dB`) | Exact latency lower bound (Lean Theorem 4) | Non-causal receptive fields are fundamentally incompatible with sub-10ms streaming without catastrophic boundary truncation |
| **`Flattened-AR-Sequential-RVQ`** | `[NOT PROMISING]` | `Q = 8` serial AR steps/frame take `12.0 ms` per `4.0 ms` frame (`RTF = 3.0 > 1.0`), yielding `16.0 ms` latency (`>10 ms`) and `800.0 ms` unbounded queue backlog after just 100 frames (`400 ms` audio) | Exact RTF overload theorem (Lean Theorem 6) | Serial codebook decoding scales $O(Q)$ per frame and cannot keep pace with `250 Hz` sub-10ms frame rates |
| **`ZeroDelay-Independent-Parallel-RVQ`** | `[NOT PROMISING]` | Predicting all `Q = 8` codebooks simultaneously at `d = 0` without conditioning on realized coarse token $c_{t,0}$ collapses SNR from `55.11 dB` to `7.31 dB` (`-47.80 dB`, `60,238x` higher MSE: `0.02814` vs `4.672e-7`) | Exact conditional residual coupling counterexample | RVQ stage $q \ge 1$ quantizes $r_{t,q} = z_t - \sum_{j<q} \hat{e}_{t,j}$; unconditioned parallel sampling leaves uncancelled coarse error |

## Reusable Verified Primitives (For Other Problems)
- **`CausalConv1D-RingBuffer` (`rvq_stream_codec.py:CausalConv1DStream`, Lean Theorem 9):** Exact streaming 1D dilated causal convolution using `(K - 1) * D` past samples and `0` future samples with `0.0` FP64 streaming-vs-offline error.
- **`ZeroCodeword-Monotonic-RVQ` (`rvq_stream_codec.py:ResidualVectorQuantizer`, Lean Theorems 1–2):** Guarantees exact residual telescoping (`1.110e-16` max err) and `0` monotonic distortion violations across all stages.
- **`Sub10ms-DelayedParallel-Schedule` (`rvq_stream_codec.py:evaluate_causal_rvq_delayed_parallel`, Lean Theorems 3 & 5):** Splits semantic (`d = 0`) and acoustic (`d = 1`) codebooks to decode all `Q = 8` codebooks in `1` parallel pass (`9.0 ms < 10.0 ms`, `RTF = 0.25`).
- **`EnergyGated-Pareto-DepthAllocator` (`rvq_stream_codec.py:evaluate_pareto_bitrate_rvq_allocator`, Lean Theorems 7, 8, 10):** Dynamically scales RVQ depth `Q(t) in {2, 8}` per frame to save `33.75%` bitrate at identical `9.0 ms` latency.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** `NonCausal-Lookahead-Codec` — using symmetric non-causal 1D convolutions with `4`-frame future lookahead in a real-time streaming codec.
  - **`breaks_at`:** At `4.0 ms/frame`, `4`-frame lookahead alone adds `16.0 ms`, pushing total latency to `21.0 ms > 10.0 ms`; truncating future taps to `0` drops streaming SNR to `8.95 dB`.
  - **`salvage`:** Replacing symmetric padding with `CausalConv1D-RingBuffer` (`(K-1)*D` past samples, `0` future) restores exact `0.0` streaming parity and `<10 ms` latency.
  - **`closeness`:** Only acceptable for offline batch encoding or non-interactive playback with `>= 25 ms` buffering tolerance.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `Flattened-AR-Sequential-RVQ` — decoding `Q = 8` RVQ codebooks serially per frame (`1.5 ms/step`).
  - **`breaks_at`:** Total serial decode time `8 * 1.5 = 12.0 ms` exceeds the `4.0 ms` frame hop (`RTF = 3.0`), creating `800.0 ms` of queue backlog in `400 ms` of audio (`16.0 ms` minimum latency).
  - **`salvage`:** Switching to `d = 1` delayed-pattern parallel decoding cuts serial steps `8x` (`1.0 ms/frame`, `RTF = 0.25`).
  - **`closeness`:** Would require `<= 0.45 ms/token` serial transformer latency (`>3.3x` faster single-token decode) or coarse `>= 20 ms` frames (violating sub-10ms).
- **`kind`:** `counterexample`
  - **`strategy`:** `ZeroDelay-Independent-Parallel-RVQ` — predicting all `Q = 8` RVQ codebooks simultaneously at delay `d = 0` without conditioning on realized coarse token $c_{t,0}$.
  - **`breaks_at`:** Conditional mismatch between realized coarse centroid $\hat{e}_{t,0}$ and unconditioned acoustic residual predictions collapses SNR from `55.11 dB` to `7.31 dB` (`-47.80 dB`, `60,238x` MSE blowup).
  - **`salvage`:** Adding a `1`-frame semantic-acoustic delay (`d = 1`, `+4.0 ms`, keeping total latency `9.0 ms < 10.0 ms`) fully restores exact conditioning and `55.11 dB` SNR.
  - **`closeness`:** Only viable for independent product quantization (PQ) over orthogonal subspaces rather than hierarchical residual VQ.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Fuse `CausalConv1D-RingBuffer` + `Sub10ms-DelayedParallel-Schedule` into a persistent FP8/INT8 streaming kernel for full-duplex speech-to-speech LLMs at `<= 6 ms` glass-to-glass audio latency.
- [ ] Replace fixed energy threshold in `ParetoBitrate-RVQ-Allocator` with a perceptual Bark-scale psychoacoustic masking gate for music + speech hybrid streams.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 5.4 / 6.4:** `[Empirical Note — Promising]` `CausalRVQ-DelayedParallel` + `ParetoBitrate-RVQ-Allocator` (`neural-audio-codec-rvq-stream/`, 10 Lean 4.36.0 core theorems) achieve bit-exact FP64 causal streaming parity (`0.0` max err, `0` codebook mismatches), `9.0 ms < 10.0 ms` end-to-end latency (`1` parallel step/frame, `RTF = 0.25`), `55.11 dB` SNR at `20.0 kbps`, and `33.75%` bitrate reduction (`13.25 kbps`, `32.14 dB` SNR) via dynamic depth allocation.
- **Section 5.4 / 6.4:** `[Empirical Note — Not Promising / Falsified]` Three streaming audio codec baselines are falsified in `neural-audio-codec-rvq-stream/`: 4-frame non-causal lookahead (`21.0 ms > 10 ms`, `8.95 dB` when truncated), flattened `Q=8` serial AR (`RTF = 3.0`, `800 ms` backlog/100 frames, `16.0 ms` latency), and zero-delay unconditioned parallel RVQ (`7.31 dB` SNR, `-47.80 dB` collapse / `60,238x` MSE blowup).
