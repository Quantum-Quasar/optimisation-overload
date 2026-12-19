# Ledger: VAD-Guided Dynamic Audio Chunking & Batched Whisper Serving
- **Directory:** `speech-whisper-chunk-vad-batch/`
- **Audit Section(s):** `Wave 69 — VAD-Guided Dynamic Audio Chunking & Batched Whisper Serving`
- **Verification Contract:** `python3 speech-whisper-chunk-vad-batch/verify.py` (`PASS`), `/usr/bin/lean speech-whisper-chunk-vad-batch/proofs.lean` (`PASS`), `pytest -q speech-whisper-chunk-vad-batch/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 69 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`VAD-DynamicChunk-SilTrim`** | `[PROMISING]` | `1.30x–1.95x` Whisper FLOPs speedup on 40–60% silence streams, `>= 99%` speech & boundary recall, `0` silence hallucinations. | Exact on zero-silence (`1.00` recall) | Packing into 30s windows still incurs trailing-window padding |
| **`VAD-BinPack-BatchedWhisper`** | `[PROMISING]` | `1.45x–2.15x` Whisper FLOPs speedup via `8s/16s/30s` length-bucketed batching, strictly beating Alg 1 with `>= 99%` recall and `0` hallucinations. | Exact on zero-silence (`1.00` recall) | Requires variable-length encoder buckets or ragged FlashAttention masks |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving `>14x` 8s-bucket attention savings and `80%` unbucketed padding waste. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Fixed30s-Pad-NoVAD`** | `[NOT PROMISING]` | `1.00x` baseline; wastes `40–60%` compute on silence and incurs pure-silence repetition hallucinations. | Exact baseline | Fixed 30s stride processes dead air identically to speech |
| **Dead End D2: `HardZeroHangover-VAD`** | `[NOT PROMISING]` | Drops quiet consonant boundary recall below `15%`. | Lossy (clips edges) | Energy threshold without hangover chops plosives/fricatives |
| **Dead End D3: `NaiveBatch30s-Unbucketed`** | `[NOT PROMISING]` | Wastes `>= 70%` of encoder frames padding short utterances to 30s (`> 2x` slower than Alg 2). | Inefficient | Per-utterance 30s padding destroys VAD compute gains |

## Reusable Verified Primitives (For Other Problems)
- **`_vad_extract_segments` + `whisper_window_flops`** (`speech-whisper-chunk-vad-batch/simulator.py`): Symmetric-hangover energy VAD and Whisper-large-v3 encoder-decoder FLOPs model.
- **Lean 4.36.0 VAD & Bucketing Theorems (`speech-whisper-chunk-vad-batch/proofs.lean`)**: 10 zero-dependency theorems (`vad_exact_frames_saved`, `bucket8s_14x_less_quadratic_attn_than_30s`, `unbucketed_30s_wastes_80pct_on_6s_utts`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D2 — Run aggressive energy-threshold VAD with `0ms` hangover padding.
  - **`breaks_at`:** Low-energy `150ms` consonant onsets/offsets fall below the energy threshold, dropping boundary recall below `15%` and spiking WER.
  - **`salvage`:** Frame-level energy VAD cleanly separates speech cores from silence once dilated by symmetric hangover.
  - **`closeness`:** Add `200ms` (`20`-frame) symmetric hangover (`hangover_200ms_covers_150ms_consonant_edge`).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D3 — Trim silence with VAD, then pad every individual 5–7s utterance back out to Whisper's fixed 30s window to form dense batches.
  - **`breaks_at`:** Padding 6s utterances to 30s wastes `80%` of encoder frames (`unbucketed_30s_wastes_80pct_on_6s_utts`), making serving `> 2x` slower than bucketed batching.
  - **`salvage`:** VAD utterance segmentation is sound; only the batching geometry needs length bucketing.
  - **`closeness`:** Route utterances into `8s / 16s / 30s` length buckets (`VAD-BinPack-BatchedWhisper`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `VAD-BinPack-BatchedWhisper` with speculative decoding on the Whisper decoder for further end-to-end latency reduction.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 69 (VAD-Guided Whisper Chunking + Bucketed Batching):** `[Empirical Note — Promising]` `VAD-DynamicChunk-SilTrim` (`1.30x–1.95x`) and `VAD-BinPack-BatchedWhisper` (`1.45x–2.15x` via 8s/16s/30s buckets) eliminate silent-frame compute waste and silence hallucinations with `>= 99%` speech/boundary recall and `10` Lean 4.36.0 proofs (`speech-whisper-chunk-vad-batch/`).
- **Wave 69:** `[Empirical Note — Not Promising / Falsified]` Fixed 30s no-VAD serving (`40–60%` waste + hallucinations), `0ms`-hangover VAD (`< 15%` boundary recall), and unbucketed 30s-padded VAD batching (`>= 70%` padding waste) are falsified (`speech-whisper-chunk-vad-batch/`).
