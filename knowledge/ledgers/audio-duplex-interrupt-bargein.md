# Ledger: Full-Duplex Conversational Speech Barge-In, AEC & Speculative Turn-Taking
- **Directory:** `audio-duplex-interrupt-bargein/`
- **Audit Section(s):** `Section 4.10.6` (Wave 20: Real-Time Duplex Audio Frontiers; composes with `speech-codec-streaming-lab/` Sec 4.10.4 and `unified-byte-audio-vlm/` Sec 4.10.5)
- **Verification Contract:** `python3 audio-duplex-interrupt-bargein/verify.py` (`PASS`), `/usr/bin/lean audio-duplex-interrupt-bargein/proofs.lean` (`PASS`, 10 theorems, 0 `sorry`, 0 custom axioms), `pytest -q audio-duplex-interrupt-bargein/` (`PASS`)
- **Last Updated:** Wave 20 / Loop 3 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`DualStream-BargeGuard` + `ZeroCopy-KVRingSpec`** (`dualstream_bargeguard_kvring`) | `[PROMISING]` | `p95_sil = 105.5 ms` (`<120 ms`), `p95_resp = 140.58 ms` (`<180 ms`, `6.37x` vs full prefill, `6.04x` vs half-duplex), `0.00%` echo FPR, `1.50%` backchannel FPR (`0.75%` combined `<2%`), `95.50%` interrupt recall, `0.00%` pause cut, `44.11 dB` total ERLE, `100.0%` KV parity (`0` mismatches, `0.0` FP64 err) | KV rollback & Soft-Duck exact (`0` err); classifier calibrated Neyman-Pearson (`<2%` FPR) | Requires causal far-end AEC reference, `<=20 ms` micro-frame DSP access, and `12.5 Hz` Mimi RVQ-1 semantic stream; degrades if extreme nonlinear clipping exceeds `RES` floor (`ERL < 2 dB`) or severe reverberation (`RT60 > 600 ms`) exceeds `L = 192` NLMS taps |
| **`DualStream-BargeGuard` + `ZeroCopy-KVRingBuffer` (No EoT Prefetch)** (`dualstream_bargeguard_nospec`) | `[PROMISING]` | `p95_sil = 105.5 ms`, `p95_resp = 192.22 ms` (`<200 ms` duplex SLA, `+51.64 ms` vs full stack), `0.75%` combined FPR, `95.50%` recall, `100.0%` KV parity | Exact KV rollback | Passes `200 ms` SLA with zero speculative compute waste, but misses the `<180 ms` stretch bound without speculative EoT prefetch |
| **Hybrid AEC + 120 ms Acoustic-Only Hangover + KV Ring** (`aec_acoustic_120ms_kvring`) | `[MIXED]` | `0.00%` echo FPR, `99.50%` recall, `100.0%` KV parity, but **`85.75%` backchannel FPR** (`42.88%` combined FPR), `14.00%` pause cut, and `243.28 ms` p95 response (`>200 ms`) | Exact KV rollback | Acoustic-only VAD cannot separate near-end backchannels ("uh-huh", "yeah") from genuine floor-taking interrupts because both pass through AEC cleanly |
| **Dead End #1: Energy-Only VAD Without AEC** (`energy_vad_no_aec`) | `[NOT PROMISING]` | **`84.00%` self-echo FPR** (`>60%` cliff), `96.25%` backchannel FPR (`90.12%` combined FPR), `43.00%` pause cut | Falsified | Loud room echo (`ERL = 6–11.5 dB`) exceeds mic energy threshold continuously during agent speech |
| **Dead End #2: Aggressive 50 ms Acoustic-Only VAD** (`aggressive_50ms_vad`) | `[NOT PROMISING]` | **`98.00%` backchannel FPR** (`49.88%` combined FPR) and **`80.00%` mid-sentence pause truncation** (despite `1.75%` echo FPR with AEC) | Falsified | `50 ms` acoustic-only trigger fires on every short continuer and chops natural `120–340 ms` intra-turn thinking pauses |
| **Dead End #3: Naive Full-Prefill KV Recomputation on Barge-In** (`naive_full_prefill_rollback`) | `[NOT PROMISING]` | **`p95_resp = 895.84 ms`** (`p50 = 794.05 ms`, `>500 ms` cliff; `6.37x` slower than `ZeroCopy-KVRingSpec`) despite `105.5 ms` silence and `0.75%` FPR | Exact recompute (latency falsified) | Dropping and re-prefilling `5K–7.6K` history tokens on 7B BF16 H100 explodes TTFT past `500 ms` |
| **Dead End #4: Half-Duplex Turn-Locked Silence Timeout (`>700 ms`)** (`half_duplex_turn_locked`) | `[NOT PROMISING]` | **`p95_sil = 756.0 ms`**, **`p95_resp = 848.94 ms`** (`>700 ms` cliff), **`0.00%` mid-speech barge-in recall** | Exact timeout lower bound | Structural turn-locking forbids user interruption during agent speech and destroys conversational naturalness |

## Reusable Verified Primitives (For Other Problems)
- **`ZeroCopy-KVRingBuffer` (`audio-duplex-interrupt-bargein/src/kv_ring_buffer.py`, Lean Theorems 5–6)**: Exact $O(1)/O(\log W)$ timestamp-indexed KV-cache ring-buffer rollback + isolated speculative branch commit/discard with `0` token mismatches, `0.0` FP64 attention drift, and `0` leaked pages. Reusable for any speculative streaming LLM, multimodal real-time agent, or tree-speculative decoder requiring exact prefix rewind.
- **`DualStream-BargeGuard` Two-Phase Soft-Duck FSM (`audio-duplex-interrupt-bargein/src/barge_classifier.py`, Lean Theorems 7 & 9)**: Reversible `40 ms` gain-only attenuation (`0` KV mutation) followed by Neyman-Pearson dual-stream LLR confirmation (`<=1.5%` per-class FPR $\implies <2\%$ combined FPR). Reusable for any low-latency interruptible multimodal agent.
- **`HybridSubbandAEC` (`audio-duplex-interrupt-bargein/src/aec_dsp.py`)**: Causal `10 ms` sub-frame NLMS with coherence-gated double-talk freezing + nonlinear residual echo suppressor achieving `44.11 dB` total ERLE across 8 RIR rooms.
- **`Speculative EoT Break-Even Inequality` (`audio-duplex-interrupt-bargein/proofs.lean`, Theorem 8)**: Machine-checked exact iff condition $p \cdot (G + C) > 1000 \cdot C$ for gating speculative decoding/prefetching across any turn-taking or tool-call anticipation pipeline.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier` (Dead End #1: Energy-Only VAD Without AEC)
  - **`strategy`:** Detect user barge-in by thresholding raw microphone RMS energy/SNR (`>= 15 dB`) without subtracting far-end speaker playback.
  - **`breaks_at`:** Open-speaker acoustic coupling with `ERL = 6–11.5 dB` produces `~19.5 dB` raw echo SNR, causing **`84.00%` self-echo false barge-ins** (`>60%` failure threshold) and continuous agent self-muting.
  - **`salvage`:** Fast `20 ms` energy onset envelope remains useful *strictly downstream* of causal Hybrid AEC as Stream A's Soft-Duck gate.
  - **`closeness`:** Only works when users wear closed-back headphones (`ERL > 35 dB`) with zero acoustic speaker-to-mic bleed.

- **`kind`:** `counterexample` (Dead End #2: Aggressive 50 ms Acoustic-Only VAD)
  - **`strategy`:** Pair Hybrid AEC with an aggressive `50 ms` post-AEC acoustic VAD threshold (`SNR >= 7 dB`) and `160 ms` pause cutoff to minimize barge-in latency (`79.5 ms` p95 silence).
  - **`breaks_at`:** Near-end backchannels ("uh-huh", "yeah", `85–390 ms`, `13.5 dB` post-AEC SNR) pass cleanly through AEC, causing **`98.00%` backchannel false barge-ins** (`49.88%` combined FPR) and **`80.00%` truncation of natural `120–340 ms` mid-sentence user pauses**.
  - **`salvage`:** `40–50 ms` acoustic onset detection is ideal for triggering **reversible Soft-Duck** (`-12 dB`, `0` KV mutation), never irreversible Hard-Barge.
  - **`closeness`:** Only viable for push-to-talk command interfaces with no conversational backchannels or multi-clause utterances.

- **`kind`:** `hardware_wall` (Dead End #3: Naive Full-Prefill KV Recomputation on Barge-In Rollback)
  - **`strategy`:** On confirmed barge-in, discard the mutated KV cache and re-prefill the exact heard conversation history from scratch to guarantee exact state consistency.
  - **`breaks_at`:** On a 7B BF16 GQA model (H100 SXM5) at `5K–7.6K` history tokens (`95 us/tok` incl. audio re-encode + KV rebuild), recomputation takes `486–730 ms`, blowing up p95 interrupt-to-response latency to **`895.84 ms`** (`>500 ms` cliff; `6.37x` slower than `ZeroCopy-KVRingSpec`).
  - **`salvage`:** Serves as the exact mathematical reference oracle for verifying bit-exact `ZeroCopy-KVRingSpec` attention parity (`0.0` FP64 error).
  - **`closeness`:** Only meets `<180 ms` on ultra-short `<400`-token single-turn sessions where full prefill stays under `40 ms`.

- **`kind`:** `known_barrier` (Dead End #4: Half-Duplex Turn-Locked Silence Timeout >700 ms)
  - **`strategy`:** Mute microphone input while the agent speaks and wait for a `750 ms` continuous silence timeout before committing end-of-turn.
  - **`breaks_at`:** Structurally enforces **`0.00%` mid-utterance barge-in recall** and pushes turn-taking latency to **`756.0 ms` p95 silence / `848.94 ms` p95 response** (`>700 ms` naturalness cliff, Lean Theorem 4).
  - **`salvage`:** Guarantees `0.00%` echo and backchannel false positives; useful only as a fallback mode under catastrophic microphone failure or severe multi-talker background noise (`SNR < 0 dB`).
  - **`closeness`:** Cannot achieve `<200 ms` duplex conversation without removing turn-locking and replacing fixed silence timeouts with causal AEC + semantic EoT prediction.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `HybridSubbandAEC` to multi-channel microphone arrays (beamforming + partitioned-block frequency-domain Kalman AEC) for `RT60 > 500 ms` reverberant conference rooms.
- [ ] Compose `ZeroCopy-KVRingSpec` with `speech-codec-streaming-lab/` (`25 Hz` Mimi) and `unified-byte-audio-vlm/` (`OmniPatch-Router`) to test full-duplex screen-share + barge-in KV rollback across vision+audio pages.
- [ ] Evaluate multilingual backchannel prosody drift (e.g., Japanese *aizuchi* high-frequency backchannels vs. English continuers) under online conformal calibration (`online-conformal-agent-ood/`).

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.10.6:** `[Empirical Note — Promising]` `DualStream-BargeGuard` (10 ms causal NLMS+RES Hybrid AEC + Neyman-Pearson semantic-prosodic Mimi RVQ-1 classifier + 40 ms zero-mutation Soft-Duck FSM) composed with `ZeroCopy-KVRingSpec` ($O(1)$ timestamped KV-rollback ring buffer + speculative EoT prefetch) achieves `105.5 ms` p95 interrupt-to-silence, `140.58 ms` p95 interrupt-to-response (`<180 ms`), `0.75%` combined echo/backchannel FPR (`<2%`), `95.50%` recall, and `100.0%` exact KV rollback parity (`0` mismatches, `0.0` FP64 error; 10 Lean 4.36.0 core theorems verified).
- **Section 4.10.6:** `[Empirical Note — Not Promising / Falsified]` Energy-only VAD without AEC triggers `84.00%` self-echo false interrupts; aggressive `50 ms` acoustic-only VAD triggers `98.00%` backchannel false interrupts and truncates `80.00%` of mid-sentence pauses; naive full-prefill KV rollback blows up p95 response latency to `895.84 ms` (`>500 ms`); half-duplex `750 ms` turn-locked silence timeouts yield `0.00%` barge-in recall and `848.94 ms` p95 turn latency (`>700 ms`).
