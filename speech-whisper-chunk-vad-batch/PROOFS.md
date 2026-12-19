# Formal Proofs: VAD-Guided Dynamic Audio Chunking & Batched Whisper Serving

All 10 core arithmetic and structural theorems are machine-checked in `proofs.lean` (pure Lean 4.36.0 core `Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms).

## 1. Exact Silent-Frame Elimination
For an audio stream with `speech` active frames and `silence` silent frames, fixed 30s serving processes `speech + silence` frames while VAD with hangover `H` processes `speech + H` frames, saving `silence - H` frames (`vad_strictly_beats_fixed`, `vad_exact_frames_saved`). On a 60%-silence call-center stream, VAD cuts processed frames by `> 55%` (`callcenter_60pct_silence_saves_over_55pct`).

## 2. Quadratic Encoder Savings via Length Bucketing
Whisper's encoder attention scales quadratically in token count ($50\text{ tok/s}$). Serving an utterance in an `8s` (`400`-token) bucket instead of padding to `30s` (`1500` tokens) reduces quadratic encoder attention FLOPs by `> 14x` (`bucket8s_14x_less_quadratic_attn_than_30s`), and a `16s` (`800`-token) bucket cuts it by `> 3.5x` (`bucket16s_3_5x_less_quadratic_attn_than_30s`).

## 3. Hangover Safety vs. Unbucketed Padding Waste
A `200ms` (`20`-frame) hangover strictly covers `150ms` (`15`-frame) quiet consonant onsets/offsets (`hangover_200ms_covers_150ms_consonant_edge`), whereas `0ms` hangover clips them. Conversely, padding each 6-second VAD utterance individually to 30s wastes exactly `80%` of encoder frames (`unbucketed_30s_wastes_80pct_on_6s_utts`).
