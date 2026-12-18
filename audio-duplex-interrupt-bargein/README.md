# Full-Duplex Conversational Speech Barge-In, AEC & Speculative Turn-Taking (`audio-duplex-interrupt-bargein`)

**Wave 20 (7-Loop Extension 3/7 — Real-Time Duplex Audio Frontiers)** · Audit Section 4.10.6 · Date: 2026-12-18

Prior audio labs (`speech-codec-streaming-lab/`, `unified-byte-audio-vlm/`) solved the codec framing bottleneck via 12.5 Hz Mimi split semantic-acoustic RVQ (`80 ms` causal frames). In real-world full-duplex voice agents, however, the dominant systems & signal-processing bottleneck is **barge-in and turn-taking**:
1. Canceling nonlinear loudspeaker self-echo during double-talk without distorting the user's voice.
2. Distinguishing **genuine user barge-in** from **self-echo** and **conversational backchannels** ("uh-huh", "yeah") within `<180 ms` p95 at `<2%` false barge-in rate.
3. Rolling back speculative TTS/codec and temporal LLM KV-cache frames to the exact last *heard* timestamp with `100%` exact state consistency—without paying a `>500 ms` full-prefill recomputation stall.

---

## Novel Algorithms

### 1. `DualStream-BargeGuard` (`src/aec_dsp.py`, `src/barge_classifier.py`)
- **Causal 10 ms Hybrid Subband AEC**: Partitioned NLMS linear echo canceller (`L = 192` taps at 24 kHz) with coherence-gated double-talk step-size freezing (`24.18 dB` linear ERLE) + causal Wiener/RES nonlinear residual echo suppressor (`44.11 dB` total ERLE across 8 synthetic RIR rooms with loudspeaker soft-clipping).
- **Calibrated Neyman-Pearson Dual-Stream Classifier**: Fuses fast `20 ms` post-AEC acoustic features (residual SNR, far-end coherence $\gamma_{xy}^2$) with `12.5 Hz` Mimi RVQ-1 semantic-prosodic features (lexical intent novelty + pitch slope $dF_0/dt$) via a Neyman-Pearson log-likelihood ratio ($\tau_{\text{NP}} = 3.95$) calibrated to bound per-class FPR $\le 1.5\%$ (`<2%` combined).
- **Two-Phase Soft-Duck $\rightarrow$ Hard-Barge FSM**: Enters reversible `-12 dB` Soft-Duck at `40 ms` (`0` KV mutation), confirming Hard-Barge at `60–76 ms` only when LLR $\ge \tau_{\text{NP}}$; rejected backchannels smoothly unduck with zero dialogue disruption.

### 2. `ZeroCopy-KVRingSpec` (`src/kv_ring_buffer.py`)
- **Exact $O(1)$ KV-Rollback Ring Buffer**: Tracks a committed heard watermark `committed_pos` and bounded speculative frontier `spec_pos` (`W_ring = 64`) tagged with exact acoustic playout timestamps. On barge-in at $t_{\text{barge}}$, rewinds pointers in $O(1) / O(\log W)$ (`0.25 ms`) to exact $k^* = \max \{ i \le \text{spec\_pos} : t_{\text{playout}}[i] \le t_{\text{barge}} \}$, reclaiming unplayed pages with `0` leaks and `0.000e+00` FP64 causal attention error (`100.0%` exact parity vs. clean prefill).
- **Speculative End-of-Turn (EoT) Prefetch**: When causal prosodic EoT probability exceeds the analytical break-even threshold ($p > C / (G + C) = 7.69\%$, triggered conservatively at $p \ge 55\%$), prefetches $K_{\text{spec}} = 2$ Mimi response frames on an isolated ring tail, cutting p95 interrupt-to-response latency by `51.64 ms` (`192.22 ms` $\rightarrow$ `140.58 ms`).

---

## Headline Quantitative Results (`seed=2026`, `N=1,400` duplex events, 8 RIR rooms)

| Method | Verdict | p95 Silence | p95 Response | Echo FPR | BC FPR | Combined FPR | Interrupt Recall | Pause Cut | KV Exact? |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`dualstream_bargeguard_kvring`** | `[PROMISING]` | **105.5 ms** | **140.6 ms** | **0.00%** | **1.50%** | **0.75%** | **95.50%** | **0.00%** | **100.0% (0 err)** |
| `dualstream_bargeguard_nospec` | `[PROMISING]` | 105.5 ms | 192.2 ms | 0.00% | 1.50% | 0.75% | 95.50% | 0.00% | 100.0% (0 err) |
| `aec_acoustic_120ms_kvring` | `[MIXED]` | 149.5 ms | 243.3 ms | 0.00% | 85.75% | 42.88% | 99.50% | 14.00% | 100.0% (0 err) |
| `energy_vad_no_aec` | `[NOT PROMISING]` | 69.5 ms | 161.5 ms | **84.00%** | 96.25% | 90.12% | 99.50% | 43.00% | 100.0% |
| `aggressive_50ms_vad` | `[NOT PROMISING]` | 79.5 ms | 170.2 ms | 1.75% | **98.00%** | 49.88% | 100.00% | **80.00%** | 100.0% |
| `naive_full_prefill_rollback` | `[NOT PROMISING]` | 105.5 ms | **895.8 ms** | 0.00% | 1.50% | 0.75% | 95.50% | 0.00% | 100.0% |
| `half_duplex_turn_locked` | `[NOT PROMISING]` | **756.0 ms** | **848.9 ms** | 0.00% | 0.00% | 0.00% | **0.00%** | 0.00% | 100.0% |

---

## Formal Machine-Checked Proofs (`PROOFS.md`, `proofs.lean`)

10 theorems machine-checked in pure **Lean 4.36.0 core** (`Init` only, zero `Mathlib`, `0 sorry`, `0` custom axioms) covering:
1. End-to-end interrupt-to-silence & response latency budget decomposition (`<120 ms` / `<180 ms`).
2. Structural `>500 ms` lower bound for naive full-prefill rollback and `>700 ms` lower bound for half-duplex turn-locked silence timeouts.
3. Exact KV ring-buffer prefix rollback equivalence & zero page-leak conservation.
4. Neyman-Pearson combined `<2%` false barge-in bound from `<=1.5%` per-class bounds.
5. Exact speculative EoT prefetch break-even inequality (`p * (G + C) > 1000 * C`).
6. Two-phase Soft-Duck zero-mutation & Hard-Barge bounded-rewind invariant.

---

## Exact Reproduction Commands

```bash
# 1. Machine-check all 10 Lean 4.36.0 core proofs (0 sorry, 0 custom axioms)
/usr/bin/lean audio-duplex-interrupt-bargein/proofs.lean

# 2. Run deterministic verification contract (all parity, SLO, and dead-end gates)
python3 audio-duplex-interrupt-bargein/verify.py

# 3. Run full benchmark table
(cd audio-duplex-interrupt-bargein && python3 -m src.benchmark)

# 4. Run unit & parity tests
pytest -q audio-duplex-interrupt-bargein/
```
