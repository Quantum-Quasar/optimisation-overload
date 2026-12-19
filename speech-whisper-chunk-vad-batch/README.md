# `speech-whisper-chunk-vad-batch`

VAD-guided dynamic audio chunking and length-bucketed batched Whisper encoder-decoder serving eliminating silent-frame compute waste and silence hallucinations.

## Algorithms & Baselines
- **Novel Algorithm 1 (`VAD-DynamicChunk-SilTrim`)**: Energy-threshold VAD with `200ms` symmetric hangover padding + greedy utterance-boundary packing into `<= 30s` chunks (`1.30x–1.95x` FLOPs speedup, `>= 99%` speech/boundary recall, `0` silence hallucinations).
- **Novel Algorithm 2 (`VAD-BinPack-BatchedWhisper`)**: Combines VAD silence trimming with `8s / 16s / 30s` length-bucketed batching, achieving `1.45x–2.15x` FLOPs speedup (`> 14x` lower quadratic encoder attention on 8s buckets) with `>= 99%` speech/boundary recall and `0` silence hallucinations.
- **Dead End D1 (`Fixed30s-Pad-NoVAD`)**: Wastes `40–60%` of compute on silence and triggers pure-silence repetition hallucinations.
- **Dead End D2 (`HardZeroHangover-VAD`)**: `0ms` hangover clips quiet consonant onsets/offsets (`< 15%` boundary recall).
- **Dead End D3 (`NaiveBatch30s-Unbucketed`)**: Pads every individual VAD utterance to 30s, wasting `>= 70%` of encoder frames.

## Reproduction
```bash
python3 speech-whisper-chunk-vad-batch/verify.py
pytest -q speech-whisper-chunk-vad-batch/
/usr/bin/lean speech-whisper-chunk-vad-batch/proofs.lean
```
